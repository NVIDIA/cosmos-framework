# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise request resolution, entrypoint dispatch and local output behavior."""

import ast
import dataclasses
import hashlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any, get_type_hints

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import tyro
from omegaconf import OmegaConf
from PIL import Image

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_IMAGE, tokenize_caption
from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.config import loader
from cosmos_framework.inference.config.document import make_inference_document
from cosmos_framework.inference.loading import pipeline as loading_pipeline
from cosmos_framework.inference.loading.mot import DiffusersSnapshot
from cosmos_framework.inference.optimization.vae_compile import VisionCodecOptions
from cosmos_framework.inference.pipelines.omni import OmniInference
from cosmos_framework.inference.pipelines.reasoner import generate_qwen3_vl_reasoner_text
from cosmos_framework.inference.postprocessing import media
from cosmos_framework.inference.preprocessing import batching, prompts
from cosmos_framework.inference.preprocessing.omni_requests import (
    ModelMode,
    OmniSampleOverrides,
    OmniSetupArgs,
)
from cosmos_framework.inference.preprocessing.prompts import _PUBLIC_INFERENCE_CAPTIONS
from cosmos_framework.inference.preprocessing.requests import ConfigOverrides, SampleOutputs
from cosmos_framework.inference.services.guardrails.core import (
    ContentSafetyGuardrail,
    GuardrailRunner,
    PostprocessingGuardrail,
)
from cosmos_framework.runtime.io import video_writer
from cosmos_framework.runtime.manifests import mot as mot_manifest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class RecordingTokenizer:
    """Chat-template tokenizer stand-in: markers below 100, text as 100 + code point."""

    eos_token_id = 2
    pad_token_id = None

    def apply_chat_template(
        self, conversation: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool, **kwargs: Any
    ) -> list[int]:
        assert tokenize and add_generation_prompt
        ids = [1]
        for message in conversation:
            ids.append(10 if message["role"] == "system" else 11)
            ids.extend(100 + ord(character) for character in message["content"])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return "".join(chr(index - 100) for index in ids if index >= 100)


class RecordingNet:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.reply = "a blue cube"

    def generate_reasoner_text(self, **kwargs: Any) -> torch.Tensor:
        self.calls.append(kwargs)
        return torch.tensor([[100 + ord(character) for character in self.reply] + [2]])  # [1,T_new]


class RecordingPipeline:
    def __init__(self, snapshot: DiffusersSnapshot) -> None:
        self.snapshot = snapshot
        self.dtype = torch.bfloat16
        self.device = torch.device("cpu")
        self.calls: list[dict[str, Any]] = []
        self.use_system_prompt = False
        self.net: Any = RecordingNet()
        self.text_tokenizer: Any = RecordingTokenizer()
        self.special_tokens = {"eos_token_id": 2}

    def generate(self, captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
        self.calls.append({"prompts": captions, **kwargs})
        return [torch.zeros(1, 3, kwargs["num_frames"], kwargs["height"], kwargs["width"], dtype=self.dtype)]

    def tokenize_caption(self, text: str, *, system_prompt: str | None = None) -> list[int]:
        return tokenize_caption(text, self.text_tokenizer, False, self.use_system_prompt, system_prompt)


def _text_ids(text: str) -> list[int]:
    return [100 + ord(character) for character in text]


def _snapshot(root: Path) -> DiffusersSnapshot:
    # Explicit test artifact settings: no full Config/Trainer or HF downloads.
    return DiffusersSnapshot(
        root,
        {
            "model": {
                "config": {
                    "resolution": "256",
                    "input_caption_key": "ai_caption",
                    "parallelism": {"precision": "bfloat16"},
                    "tokenizer": {"temporal_compression_factor": 4},
                    "vlm_config": {"model_name": "nvidia/Cosmos3-Nano-Reasoner", "use_system_prompt": False},
                    "video_temporal_causal": False,
                    # RF-032-7 (VTC-017): every published config carries sound_gen (Nano / Super true, Edge false); the
                    # Nano-like fixture gains it so an admitted enable_sound request reaches the original's later validations.
                    "sound_gen": True,
                }
            }
        },
        {"dtype": "bfloat16"},
        {},
        {},
    )


@pytest.fixture
def pipeline(tmp_path: Path) -> RecordingPipeline:
    return RecordingPipeline(_snapshot(tmp_path))


class RecordingProcessor:
    """Multimodal processor stand-in: the tokenizer's ids with one marker per medium (20 image, 21 video), its pixels."""

    def __init__(self, tokenizer: RecordingTokenizer) -> None:
        self.tokenizer = tokenizer
        self.conversations: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self, conversation: list[dict[str, Any]], *, tokenize: bool, add_generation_prompt: bool, return_tensors: str
    ) -> dict[str, torch.Tensor]:
        assert tokenize and add_generation_prompt and return_tensors == "pt"
        self.conversations.append(conversation)
        ids, pixels = [1], {}
        for message in conversation:
            ids.append(10 if message["role"] == "system" else 11)
            content = message["content"]
            for item in [{"type": "text", "text": content}] if isinstance(content, str) else content:
                if item["type"] == "text":
                    ids.extend(_text_ids(item["text"]))
                    continue
                frames = [item["image"]] if item["type"] == "image" else item["video"]
                ids.append(20 if item["type"] == "image" else 21)
                key, grid = (
                    ("pixel_values", "image_grid_thw")
                    if item["type"] == "image"
                    else (
                        "pixel_values_videos",
                        "video_grid_thw",
                    )
                )
                pixels = {
                    key: torch.stack([torch.from_numpy(np.asarray(frame)) for frame in frames]),  # [T,H,W,3]
                    grid: torch.tensor([[len(frames), frames[0].height, frames[0].width]]),  # [1,3]
                }
        # Unbatched ids, as the processor wrapper returns them (data/reasoner/processors/qwen3vl_processor.py).
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.ones(len(ids), dtype=torch.long), **pixels}


@pytest.fixture
def multimodal(pipeline: RecordingPipeline) -> RecordingPipeline:
    """The pipeline stand-in with what a model loaded with its visual tower exposes to the reasoner prefill."""
    tokenizer = pipeline.text_tokenizer
    pipeline.net.language_model = SimpleNamespace(visual=object())
    pipeline.vlm_processor = RecordingProcessor(tokenizer)
    pipeline.vlm_tokenizer = tokenizer
    pipeline.llm_special_tokens = pipeline.special_tokens
    pipeline.tensor_kwargs = {"device": pipeline.device}
    pipeline.parallel_dims = None  # single process: no CP / CFGP broadcast
    pipeline.detokenize_text = lambda ids, *, skip_special_tokens: [
        tokenizer.decode(row.tolist(), skip_special_tokens=skip_special_tokens) for row in ids
    ]
    return pipeline


def _request(tmp_path: Path, **fields: Any) -> Path:
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"name": "sample", "prompt": "A red cube.", "num_frames": 1, **fields}))
    return path


def test_t2i_cli_preserves_defaults_overrides_metadata_and_pixels(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path, seed=4, num_outputs=2)
    options = tyro.cli(runner.InferenceArgs, args=["-i", str(request), "-o", str(tmp_path / "out"), "--seed", "9"])
    results = runner.run_inference(options.input, options.output, sample_overrides=options.sample, pipeline=pipeline)
    assert [call["seed"] for call in pipeline.calls] == [[9], [10]]
    assert all(call["num_steps"] == 50 and call["guidance"] == 4.0 and call["shift"] == 3 for call in pipeline.calls)
    assert pipeline.calls[0]["prompts"] == [
        (
            "A red cube. This image is of 256x256 resolution."
            if _PUBLIC_INFERENCE_CAPTIONS
            else "A red cube.\n\nMeta: This image is of 256x256 resolution."
        )
    ]
    for index, result in enumerate(results):
        assert result.status == "success"
        directory = tmp_path / "out" / "sample" / str(index)
        assert result.outputs[0].files == [directory / "vision.jpg"]
        saved = json.loads((directory / "sample_outputs.json").read_text())
        assert saved["args"]["seed"] == 9 + index
        with Image.open(directory / "vision.jpg") as picture:
            assert picture.size == (256, 256)
            assert np.asarray(picture).min() == np.asarray(picture).max() == 127


@pytest.mark.parametrize(("output_range", "level"), [(None, 0.5), ("[-1,1]", 0.5), ("[0,1]", 0.0)])
def test_generated_pixels_are_normalized_by_the_range_the_active_vision_decoder_declares(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, output_range: str | None, level: float
) -> None:
    # legacy: inference.py:_decode_vision_latent -- a [0,1] decoder (TAEHV Super) is saved as decoded, the Wan [-1,1]
    # range (also the default of a decoder that declares none) through (1 + x) / 2; the pipeline generates zeros.
    if output_range is not None:
        pipeline.tokenizer_vision_gen = SimpleNamespace(get_output_range=lambda: output_range)
    saved: list[torch.Tensor] = []
    monkeypatch.setattr(inferencer, "_save_vision", lambda video, path, **kwargs: saved.append(video) or [path])
    (result,) = runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline)
    assert result.status == "success"
    assert tuple(saved[0].shape) == (3, 1, 256, 256)
    assert saved[0].min() == saved[0].max() == level
    pipeline.tokenizer_vision_gen = SimpleNamespace(get_output_range=lambda: "[0,255]")
    with pytest.raises(ValueError, match=re.escape("Unsupported vision decoder output range: [0,255]")):
        runner.run_inference([_request(tmp_path)], tmp_path / "unsupported", pipeline=pipeline)


def test_jsonl_i2v_uses_relative_image_prompt_paths_and_original_frame_rounding(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    Image.new("RGB", (71, 43), color=(255, 0, 0)).save(tmp_path / "condition.png")
    (tmp_path / "caption.txt").write_text('{"caption": "A red cube"}')
    path = tmp_path / "requests.jsonl"
    path.write_text(json.dumps({"vision_path": "condition.png", "prompt_path": "caption.txt", "num_frames": 24}) + "\n")
    saved: list[torch.Tensor] = []
    monkeypatch.setattr(inferencer, "_save_vision", lambda video, path, **kwargs: saved.append(video) or [path])
    result = runner.run_inference([path], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success"
    call = pipeline.calls[0]
    assert (call["width"], call["height"], call["num_frames"]) == (320, 192, 25)
    conditioned = call["conditioning_images"][0]
    assert tuple(conditioned.shape) == (3, 192, 320)
    assert conditioned[0].min() == 1 and conditioned[1:].max() == -1
    formatted = json.loads(call["prompts"][0])
    assert formatted["caption"] == "A red cube"
    assert formatted["duration"] == "1s" and formatted["resolution"] == {"H": 192, "W": 320}
    output_dir = tmp_path / "out" / "requests_0"
    expected_seed = int.from_bytes(hashlib.sha256(f"requests_0|{output_dir}".encode()).digest()[:4], "big") & 0x7FFFFFFF
    assert call["seed"] == [expected_seed]
    assert saved[0].dtype == torch.bfloat16 and saved[0].min() == 0.5


@pytest.mark.parametrize(
    "option",
    [
        # RF-032-7 (VTC): ``enable_sound`` is admitted on text2video / image2video / video2video since S2; the exemplar
        # refused field is now an interactive option. runner_sound_test.py pins the admission. tracked change follow-up 3b-cam:
        # ``camera_trajectory`` is admitted on every single-view route, as the original reads it (inference.py:2421-2449;
        # preprocessing/camera_trajectory_test.py pins the admission), so the exemplar is a camera field without one.
        {"camera_num_frames": 5},
        {"autoregressive": True},
        # RF-032-3 (VTC-004): ``extra`` is no longer refused -- the original accepted it for every mode and
        # wrote it to sample_args.json (common/args.py:885, :923-924); runner_action_test.py pins the pass-through.
        {"model_mode": "reasoner", "enable_sound": True},
    ],
)
@pytest.mark.parametrize("via_defaults", [False, True])
def test_unsupported_features_fail_before_build_or_generation(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    monkeypatch: pytest.MonkeyPatch,
    option: dict[str, Any],
    via_defaults: bool,
) -> None:
    if via_defaults:
        default = tmp_path / "defaults.json"
        default.write_text(json.dumps(option))
        path = _request(tmp_path, defaults_file=str(default))
    else:
        path = _request(tmp_path, **option)

    def unexpected_build(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unsupported requests must be rejected before build_sample can perform optional work")

    monkeypatch.setattr(OmniSampleOverrides, "build_sample", unexpected_build)
    with pytest.raises(ValueError, match="supports|does not support"):
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert not pipeline.calls








def test_download_failures_abort_even_with_skip_invalid_samples(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote inputs are fetched outside the skip rule, as in the original entry."""

    def failing_download(self: OmniSampleOverrides, directory: Path) -> None:
        raise ValueError("Invalid URL 'https://huggingface.co[/x.png'")

    monkeypatch.setattr(OmniSampleOverrides, "download", failing_download)
    request = _request(tmp_path)
    with pytest.raises(ValueError, match="Invalid URL"):
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline, skip_invalid_samples=True)
    assert pipeline.calls == [] and not (tmp_path / "out" / "sample" / "sample_outputs.json").exists()


def test_exported_config_applies_runtime_resolution_and_rejects_changed_topology(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    view = deepcopy(inferencer._request_view(pipeline.snapshot, None))
    view.update(cudnn_deterministic=True, cudnn_benchmark=False, job_name="standalone-job")
    view["model"]["config"]["resolution"] = "480"
    view["model"]["config"]["parallelism"]["precision"] = "float32"
    path = tmp_path / "inference.json"
    path.write_text(json.dumps(make_inference_document(view)))
    pipeline.dtype = torch.float32
    request = _request(tmp_path)
    original_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        results = runner.run_inference([request], tmp_path / "out", config_file=path, pipeline=pipeline)
        assert results[0].status == "success"
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert pipeline.calls[0]["height"] == pipeline.calls[0]["width"] == 640
        assert json.loads((tmp_path / "out" / "inference_config.json").read_text())["job_name"] == "standalone-job"
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = original_flags
    view["model"]["config"]["tokenizer"]["temporal_compression_factor"] = 8
    path.write_text(json.dumps(make_inference_document(view)))
    with pytest.raises(ValueError, match="differs from the selected checkpoint"):
        runner.run_inference([request], tmp_path / "bad", config_file=path, pipeline=pipeline)


def test_experiment_options_reach_the_original_config_route_unchanged(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy MODULE gets experiment and the dotlist as supplied; its config route expands the bracketed form."""
    published = deepcopy(inferencer._request_view(pipeline.snapshot, None))
    built: list[tuple[str, str, list[str]]] = []
    original_build_config = ConfigOverrides.build_config

    def build_config(self: ConfigOverrides) -> Any:
        built.append((self.config_file, self.experiment, list(self.experiment_overrides)))
        return original_build_config(self)

    loaded: list[tuple[str, str, list[str] | None]] = []

    def load_inference_config(config_file: str, experiment: str = "", *, overrides: list[str] | None = None) -> Any:
        loaded.append((config_file, experiment, overrides))
        return deepcopy(published)

    # No original environment is run here: the loader entry that would export the MODULE is replaced.
    monkeypatch.setattr(ConfigOverrides, "build_config", build_config)
    monkeypatch.setattr(loader, "load_inference_config", load_inference_config)
    request = _request(tmp_path)
    overrides = ["[model.config.resolution=256,trainer.cudnn.benchmark=false]", "job.name=module-job"]
    results = runner.run_inference(
        [request],
        tmp_path / "out",
        config_file=Path("projects/custom/config.py"),
        pipeline=pipeline,
        experiment="my_experiment",
        experiment_overrides=overrides,
    )
    assert results[0].status == "success"
    assert built == [("projects/custom/config.py", "my_experiment", overrides)]
    assert loaded == [
        (
            "projects/custom/config.py",
            "my_experiment",
            ["model.config.resolution=256", "trainer.cudnn.benchmark=false", "job.name=module-job"],
        )
    ]
    document = json.loads((tmp_path / "out" / "setup_args.json").read_text())
    assert document["experiment"] == "my_experiment" and document["experiment_overrides"] == overrides


@pytest.mark.parametrize("options", [{"experiment": "my_experiment"}, {"experiment_overrides": ["job.name=x"]}])
def test_experiment_options_require_a_config_file_before_request_preparation(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    def unexpected_build(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Configuration-route options without a config file must fail before request preparation")

    monkeypatch.setattr(inferencer, "_build_samples", unexpected_build)
    with pytest.raises(ValueError, match="pass config_file"):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, **options)
    assert not pipeline.calls
    assert not list((tmp_path / "out").rglob("*"))


def test_exported_document_overrides_apply_root_keys_and_keep_the_topology_check(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    view = deepcopy(inferencer._request_view(pipeline.snapshot, None))
    path = tmp_path / "inference.json"
    path.write_text(json.dumps(make_inference_document(view)))
    request = _request(tmp_path)
    # OmegaConf types a bare dotlist ``480`` as an integer; the request schema's resolution
    # literal is a string, so the value is quoted as on the original dotlist routes.
    results = runner.run_inference(
        [request],
        tmp_path / "out",
        config_file=path,
        pipeline=pipeline,
        experiment_overrides=["[model.config.resolution='480',job.name=overridden-job]"],
    )
    assert results[0].status == "success"
    assert pipeline.calls[0]["height"] == pipeline.calls[0]["width"] == 640
    assert json.loads((tmp_path / "out" / "inference_config.json").read_text())["job_name"] == "overridden-job"
    # A dotlist entry that changes any model field other than resolution/precision is
    # rejected by the published-topology check, exactly like an edited document.
    with pytest.raises(ValueError, match="differs from the selected checkpoint"):
        runner.run_inference(
            [request],
            tmp_path / "topology",
            config_file=path,
            pipeline=pipeline,
            experiment_overrides=["model.config.tokenizer.temporal_compression_factor=8"],
        )
    # Overrides on an exported document are limited to its root keys; other keys need
    # the legacy MODULE/experiment export and are refused with the loader's own error.
    with pytest.raises(ValueError, match="requires legacy configuration composition"):
        runner.run_inference(
            [request],
            tmp_path / "composition",
            config_file=path,
            pipeline=pipeline,
            experiment_overrides=["trainer.max_iter=5"],
        )
    assert len(pipeline.calls) == 1


@pytest.mark.parametrize(
    "precision_settings",
    [
        {"parallelism": {"precision": "float32"}},
        {"parallelism": {"precision": "float32"}, "precision": None},
        {"parallelism": {"precision": "float32"}, "precision": "float32"},
        {"parallelism": {"precision": None}, "precision": "float32"},
        {"parallelism": {}, "precision": "float32"},
        {"parallelism": None, "precision": "float32"},
        {"precision": "float32"},
    ],
)
def test_precision_aliases_resolve_through_public_entry(
    tmp_path: Path, pipeline: RecordingPipeline, precision_settings: dict[str, Any]
) -> None:
    settings = pipeline.snapshot.config["model"]["config"]
    settings.pop("parallelism")
    settings.update(precision_settings)
    pipeline.dtype = torch.float32

    results = runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline)

    assert results[0].status == "success"
    assert len(pipeline.calls) == 1


def test_exported_precision_conflict_rejected_before_request_preparation_or_model_loading(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = deepcopy(inferencer._request_view(pipeline.snapshot, None))
    view["model"]["config"]["precision"] = "float32"
    path = tmp_path / "inference.json"
    path.write_text(json.dumps(make_inference_document(view)))
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)

    def unexpected_build(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Conflicting precision must fail before request preparation or model loading")

    monkeypatch.setattr(inferencer, "_build_samples", unexpected_build)
    flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    with pytest.raises(
        ValueError, match="Conflicting inference precision:.*parallelism.precision=.*model.config.precision="
    ):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", config_file=path)
    assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) == flags
    assert not pipeline.calls


@pytest.mark.parametrize(
    "precision_settings",
    [
        {},
        {"parallelism": {"precision": None}},
    ],
)
def test_missing_precision_fails_clearly_before_generation(
    tmp_path: Path, pipeline: RecordingPipeline, precision_settings: dict[str, Any]
) -> None:
    settings = pipeline.snapshot.config["model"]["config"]
    settings.pop("parallelism")
    settings.update(precision_settings)
    with pytest.raises(ValueError, match="Unsupported inference precision: None"):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline)
    assert not pipeline.calls


def _fail_first_generation(pipeline: RecordingPipeline) -> None:
    """Make the first vision generation fail after it is recorded; later ones succeed as before."""
    generate = pipeline.generate

    def flaky(captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
        if not pipeline.calls:
            pipeline.calls.append({"prompts": captions, **kwargs})
            raise RuntimeError("test decode failure")
        return generate(captions, **kwargs)

    pipeline.generate = flaky


def _receipt(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "sample_outputs.json").read_text())


def test_failed_sample_writes_error_receipt_then_aborts_by_default(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    _fail_first_generation(pipeline)
    request = _request(tmp_path, seed=4, num_outputs=2)
    # The original's abort form (common/inference.py:304-308): ValueError naming the sample, chained from the error.
    with pytest.raises(ValueError, match=re.escape("Error generating sample 'sample': test decode failure")) as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert isinstance(aborted.value.__cause__, RuntimeError)
    receipt = _receipt(tmp_path / "out" / "sample" / "0")
    assert (
        receipt["status"] == "error" and receipt["message"] == "Error generating sample 'sample': test decode failure"
    )
    assert "RuntimeError" in receipt["stack_trace"] and receipt["args"]["seed"] == 4
    # The run stops at the first failure: the second output is never prepared or generated.
    assert [call["seed"] for call in pipeline.calls] == [[4]]
    assert not (tmp_path / "out" / "sample" / "1").exists()


def test_keep_going_records_the_failure_and_generates_the_remaining_samples(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    _fail_first_generation(pipeline)
    request = _request(tmp_path, seed=4, num_outputs=2)
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, keep_going=True)
    assert [result.status for result in results] == ["error", "success"]
    assert results[0].message == "Error generating sample 'sample': test decode failure"
    assert "RuntimeError" in results[0].stack_trace
    assert [call["seed"] for call in pipeline.calls] == [[4], [5]]
    for index, status in enumerate(["error", "success"]):
        assert _receipt(tmp_path / "out" / "sample" / str(index))["status"] == status
    assert results[1].outputs[0].files == [tmp_path / "out" / "sample" / "1" / "vision.jpg"]


def _requests(tmp_path: Path, *requests: dict[str, Any]) -> Path:
    path = tmp_path / "requests.jsonl"
    path.write_text("".join(json.dumps(request) + "\n" for request in requests))
    return path


def test_skip_invalid_samples_writes_skip_receipts_and_generates_the_valid_ones(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "cube.png")
    path = _requests(
        tmp_path,
        {"name": "sound", "prompt": "A red cube.", "num_frames": 1, "enable_sound": True},
        {"name": "ok", "prompt": "A red cube.", "num_frames": 1, "seed": 4},
        {
            "name": "image-reasoner",
            "model_mode": "reasoner",
            "prompt": "Describe.",
            "vision_path": "cube.png",
            "condition_frame_indexes_vision": [0],
        },
    )
    # Without the flag the first invalid request raises before anything is generated.
    with pytest.raises(ValueError, match="does not support active options: enable_sound"):
        runner.run_inference([path], tmp_path / "strict", pipeline=pipeline)
    assert pipeline.calls == [] and not (tmp_path / "strict" / "sound" / "sample_outputs.json").exists()

    results = runner.run_inference([path], tmp_path / "out", pipeline=pipeline, skip_invalid_samples=True)

    assert [(result.name, result.status) for result in results] == [
        ("sound", "skip"),
        ("image-reasoner", "skip"),
        ("ok", "success"),
    ]
    assert [call["seed"] for call in pipeline.calls] == [[4]] and pipeline.net.calls == []
    reasons = {
        "sound": "does not support active options: enable_sound",
        "image-reasoner": "Resolved conditioning must be empty",
    }
    for name, reason in reasons.items():
        receipt = _receipt(tmp_path / "out" / name)
        assert receipt["status"] == "skip" and receipt["outputs"] == [] and receipt["stack_trace"] is None
        assert receipt["message"].startswith(f"Skipping sample '{name}': ") and reason in receipt["message"]
        # The receipt retains the request as submitted, including its assigned output directory.
        assert receipt["args"]["name"] == name and receipt["args"]["output_dir"] == str(tmp_path / "out" / name)
        assert receipt["args"]["prompt"] == ("A red cube." if name == "sound" else "Describe.")
        # A skipped sample gets its receipt and nothing else: no request document, no media.
        assert sorted(p.name for p in (tmp_path / "out" / name).iterdir()) == ["sample_outputs.json"]
    assert _receipt(tmp_path / "out" / "ok")["status"] == "success"


def test_all_skipped_run_keeps_receipts_and_fails_without_loading_a_model(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    path = _requests(
        tmp_path,
        {"name": "sound", "prompt": "A red cube.", "num_frames": 1, "enable_sound": True},
        {"name": "autoregressive", "prompt": "A red cube.", "num_frames": 1, "autoregressive": True},
    )
    standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    with pytest.raises(ValueError, match=r"All 2 inference samples were skipped; see the sample_outputs.json receipts"):
        standalone.run([path], tmp_path / "out", skip_invalid_samples=True)
    assert standalone.executor is None
    assert [_receipt(tmp_path / "out" / name)["status"] for name in ("sound", "autoregressive")] == ["skip", "skip"]
    # The setup document precedes loading; the loaded-config document never follows.
    assert (tmp_path / "out" / "setup_args.json").is_file()
    assert not (tmp_path / "out" / "inference_config.json").exists()
    monkeypatch.setattr(
        sys, "argv", ["inference", "-i", str(path), "-o", str(tmp_path / "cli"), "--skip-invalid-samples"]
    )
    with pytest.raises(ValueError, match="All 2 inference samples were skipped"):
        runner.main()  # the CLI exits non-zero with the same message


def test_cli_parses_the_vision_codec_flags_and_the_route_refuses_what_it_cannot_apply(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RF-033-4: the original's three vision-codec flags (common/args.py:709-716, all False) on the runner, passed
    # through to the loader, which applies them to the codec it builds; all three are refused with a supplied pipeline.
    from cosmos_framework.inference.optimization.vae_compile import SUPPLIED_PIPELINE_MESSAGE

    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    assert (defaults.use_vae_decode_compile, defaults.use_vae_encode_compile, defaults.use_taehv_super_decoder) == (
        False,
        False,
        False,
    )
    options = tyro.cli(runner.InferenceArgs, args=[*argv, "--use-vae-decode-compile", "--use-vae-encode-compile"])
    assert options.use_vae_decode_compile and options.use_vae_encode_compile and not options.use_taehv_super_decoder
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda *args, **kwargs: recorded.update(kwargs) or [SampleOutputs(args={"name": "a"})]
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, "--use-vae-decode-compile", "--use-taehv-super-decoder"])
    runner.main()
    assert (
        recorded["use_vae_decode_compile"],
        recorded["use_vae_encode_compile"],
        recorded["use_taehv_super_decoder"],
    ) == (
        True,
        False,
        True,
    )
    monkeypatch.undo()
    for flag in ("use_taehv_super_decoder", "use_vae_encode_compile"):
        with pytest.raises(ValueError) as supplied:
            runner.run_inference([request], tmp_path / flag, pipeline=pipeline, **{flag: True})
        assert str(supplied.value) == SUPPLIED_PIPELINE_MESSAGE and pipeline.calls == []
    (result,) = runner.run_inference([request], tmp_path / "plain", pipeline=pipeline)
    assert result.status == "success"


def test_cli_parses_the_separate_vae_gpu_flag_and_the_route_refuses_it_with_encode_compile_or_a_supplied_pipeline(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RF-033-4 follow-up: the original's --use-separate-pipeline-vision-decode-gpu (common/args.py:636, :709-710,
    # default False) on the runner, passed through to the loader; refused with the original's text together with the
    # encode compile before any write, and -- a load-time codec flag like the compiles -- with a supplied pipeline.
    from cosmos_framework.inference.optimization.vae_compile import (
        SEPARATE_GPU_ENCODE_COMPILE_MESSAGE,
        SUPPLIED_PIPELINE_MESSAGE,
    )

    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    assert tyro.cli(runner.InferenceArgs, args=argv).use_separate_pipeline_vision_decode_gpu is False
    flagged = tyro.cli(runner.InferenceArgs, args=[*argv, "--use-separate-pipeline-vision-decode-gpu"])
    assert flagged.use_separate_pipeline_vision_decode_gpu is True and not flagged.use_vae_encode_compile
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda *args, **kwargs: recorded.update(kwargs) or [SampleOutputs(args={"name": "a"})]
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, "--use-separate-pipeline-vision-decode-gpu"])
    runner.main()
    assert recorded["use_separate_pipeline_vision_decode_gpu"] is True and recorded["use_vae_encode_compile"] is False
    monkeypatch.undo()
    with pytest.raises(ValueError) as excluded:
        runner.run_inference(
            [request],
            tmp_path / "excluded",
            pipeline=pipeline,
            use_vae_encode_compile=True,
            use_separate_pipeline_vision_decode_gpu=True,
        )
    assert str(excluded.value) == SEPARATE_GPU_ENCODE_COMPILE_MESSAGE and not (tmp_path / "excluded").exists()
    with pytest.raises(ValueError) as supplied:
        runner.run_inference(
            [request], tmp_path / "supplied", pipeline=pipeline, use_separate_pipeline_vision_decode_gpu=True
        )
    assert str(supplied.value) == SUPPLIED_PIPELINE_MESSAGE and pipeline.calls == []


def test_an_inferencer_reused_with_the_same_compile_settings_loads_once_and_refuses_other_settings(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RF-033-4 fix (Greptile 77532194): the executor the first run loaded is this Inferencer's, not a caller-supplied
    # pipeline, so a second run with the same compile settings proceeds without reloading; the loaded codec is not
    # reconfigured in place, so other settings (flags off included) are refused with their own text.
    from cosmos_framework.inference.optimization.vae_compile import RECONFIGURED_CODEC_MESSAGE

    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    loads: list[dict[str, Any]] = []

    def load_mot_inference(source: Path, **kwargs: Any) -> RecordingPipeline:
        loads.append(kwargs)
        return pipeline

    monkeypatch.setattr(loading_pipeline, "load_mot_inference", load_mot_inference)
    request = _request(tmp_path, seed=4)
    standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    (first,) = standalone.run([request], tmp_path / "first", use_vae_decode_compile=True)
    (second,) = standalone.run([request], tmp_path / "second", use_vae_decode_compile=True)
    assert first.status == "success" and second.status == "success"
    assert len(loads) == 1 and loads[0]["vision_codec"] == VisionCodecOptions(use_vae_decode_compile=True)
    assert len(pipeline.calls) == 2
    for other in (
        {},
        {"use_vae_encode_compile": True},
        {"use_vae_decode_compile": True, "use_vae_encode_compile": True},
    ):
        with pytest.raises(ValueError) as refused:
            standalone.run([request], tmp_path / "other", **other)
        assert str(refused.value) == RECONFIGURED_CODEC_MESSAGE
    # Refused after the setup document (the original wrote its setup arguments before loading) and before any load,
    # sample document or receipt.
    assert len(loads) == 1 and len(pipeline.calls) == 2
    assert [str(file.relative_to(tmp_path / "other")) for file in sorted((tmp_path / "other").rglob("*"))] == [
        "setup_args.json"
    ]
    # A flags-off Inferencer keeps reusing its executor across flags-off runs (the pre-RF-033-4 behaviour).
    plain = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    plain.run([request], tmp_path / "plain1")
    plain.run([request], tmp_path / "plain2")
    assert len(loads) == 2 and "vision_codec" not in loads[1]


class CachePipeline(RecordingPipeline):
    """RecordingPipeline with the pipeline surface the diffusion-cache installer patches (RF-033-3)."""

    def __init__(self, snapshot: DiffusersSnapshot) -> None:
        super().__init__(snapshot)
        self.pipeline = SimpleNamespace(
            config=SimpleNamespace(video_temporal_causal=False, teacher_forcing_kv_implementation=None),
            net=SimpleNamespace(language_model=SimpleNamespace(forward=lambda pack, **kwargs: (pack, {}))),
            parallel_dims=None,
            denoise=lambda **kwargs: {"preds_vision": []},
        )

    def generate_latents(self, prompts: list[str], **options: Any) -> list[torch.Tensor]:
        return []


def test_a_cached_executor_refuses_an_uncached_run_on_the_same_inferencer_and_the_supplied_twin(tmp_path: Path) -> None:
    # REVIEW-15264 M1 / Greptile 77564543: the module's patches cannot be removed in place, so the flag off after a
    # cached run is a settings change and is refused -- on the same Inferencer and through run_inference with a
    # supplied executor; a supplied executor port without .pipeline cannot host the cache at all (L1).
    from cosmos_framework.inference.optimization.diffusion_cache_setup import (
        REINSTALL_MESSAGE,
        UNSUPPORTED_EXECUTOR_MESSAGE,
    )

    request = _request(tmp_path)
    cached = CachePipeline(_snapshot(tmp_path))
    standalone = inferencer.Inferencer(executor=cached)
    (first,) = standalone.run([request], tmp_path / "on", diffusion_cache=True)
    assert first.status == "success" and cached.pipeline._diffusion_cache is not None and len(cached.calls) == 1
    with pytest.raises(ValueError) as refused:
        standalone.run([request], tmp_path / "off")
    assert str(refused.value) == REINSTALL_MESSAGE and len(cached.calls) == 1
    (again,) = standalone.run([request], tmp_path / "on-again", diffusion_cache=True)
    assert again.status == "success" and len(cached.calls) == 2
    twin = CachePipeline(_snapshot(tmp_path))
    runner.run_inference([request], tmp_path / "twin-on", pipeline=twin, diffusion_cache=True)
    with pytest.raises(ValueError) as refused_twin:
        runner.run_inference([request], tmp_path / "twin-off", pipeline=twin)
    assert str(refused_twin.value) == REINSTALL_MESSAGE and len(twin.calls) == 1
    plain = RecordingPipeline(_snapshot(tmp_path))
    with pytest.raises(ValueError) as unsupported:
        runner.run_inference([request], tmp_path / "plain", pipeline=plain, diffusion_cache=True)
    assert str(unsupported.value) == UNSUPPORTED_EXECUTOR_MESSAGE and plain.calls == []


def test_cli_parses_the_multiview_raw_pixel_memory_flag_and_main_forwards_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tracked change follow-up 3f: the original's --optimize-multiview-raw-pixel-memory (scripts/inference.py:55-59); omitted, each
    # sample keeps its JSON value (inferencer_multiview_admission_test pins what the value does to the requests).
    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    assert tyro.cli(runner.InferenceArgs, args=argv).optimize_multiview_raw_pixel_memory is None
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda *args, **kwargs: recorded.update(kwargs) or [SampleOutputs(args={"name": "a"})]
    )
    for flags, value in (
        ([], None),
        (["--optimize-multiview-raw-pixel-memory"], True),
        (["--no-optimize-multiview-raw-pixel-memory"], False),
    ):
        assert tyro.cli(runner.InferenceArgs, args=[*argv, *flags]).optimize_multiview_raw_pixel_memory is value
        recorded.clear()
        monkeypatch.setattr(sys, "argv", ["inference", *argv, *flags])
        runner.main()
        assert recorded["optimize_multiview_raw_pixel_memory"] is value


def test_cli_parses_the_diffusion_cache_options_and_the_route_installs_them(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RF-033-3: the original's four SeaCache setup arguments (common/args.py:832-852) on the runner: the CLI defaults
    # the cache on like scripts/inference.py:62, run_inference defaults it off like the shared setup; the resolved
    # options reach the installer once the executor exists; a negative reuse limit is refused before any write.
    from cosmos_framework.inference.optimization.diffusion_cache_setup import DiffusionCacheOptions

    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    assert defaults.diffusion_cache is True
    assert (
        defaults.diffusion_cache_thresh,
        defaults.diffusion_cache_residual_order,
        defaults.diffusion_cache_max_consecutive_cached,
    ) == (None, None, None)
    options = tyro.cli(
        runner.InferenceArgs,
        args=[
            *argv,
            "--no-diffusion-cache",
            "--diffusion-cache-thresh",
            "0.5",
            "--diffusion-cache-residual-order",
            "2",
            "--diffusion-cache-max-consecutive-cached",
            "3",
        ],
    )
    assert (
        options.diffusion_cache,
        options.diffusion_cache_thresh,
        options.diffusion_cache_residual_order,
        options.diffusion_cache_max_consecutive_cached,
    ) == (False, 0.5, 2, 3)
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda *args, **kwargs: recorded.update(kwargs) or [SampleOutputs(args={"name": "a"})]
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, "--diffusion-cache-thresh", "0.5"])
    runner.main()
    assert (
        recorded["diffusion_cache"],
        recorded["diffusion_cache_thresh"],
        recorded["diffusion_cache_residual_order"],
        recorded["diffusion_cache_max_consecutive_cached"],
    ) == (True, 0.5, None, None)
    monkeypatch.undo()
    installed: list[tuple[Any, DiffusionCacheOptions]] = []
    monkeypatch.setattr(
        inferencer,
        "install_diffusion_cache_on_executor",
        lambda executor, options: installed.append((executor, options)),
    )
    (plain,) = runner.run_inference([request], tmp_path / "plain", pipeline=pipeline)
    assert plain.status == "success" and installed == [(pipeline, DiffusionCacheOptions())]
    runner.run_inference(
        [request], tmp_path / "on", pipeline=pipeline, diffusion_cache=True, diffusion_cache_thresh=0.5
    )
    assert installed[-1] == (pipeline, DiffusionCacheOptions(enabled=True, thresh=0.5))
    with pytest.raises(ValueError, match="non-negative"):
        runner.run_inference(
            [request],
            tmp_path / "bad",
            pipeline=pipeline,
            diffusion_cache=True,
            diffusion_cache_max_consecutive_cached=-1,
        )
    assert not (tmp_path / "bad").exists()


def test_published_ar_post_saturation_switch_reaches_the_setup_receipt(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published Sim-Transfer command passes --ar-post-saturation-mode; the CLI hands it to the setup."""
    request = _request(tmp_path, seed=4)
    argv = ["-i", str(request), "-o", str(tmp_path / "cli")]
    assert tyro.cli(runner.InferenceArgs, args=argv).ar_post_saturation_mode == "default"
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda *args, **kwargs: recorded.update(kwargs) or [SampleOutputs(args={"name": "a"})]
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, "--ar-post-saturation-mode", "static-compile"])
    runner.main()
    assert recorded["ar_post_saturation_mode"] == "static-compile"
    monkeypatch.undo()
    runner.run_inference([request], tmp_path / "out", pipeline=pipeline, ar_post_saturation_mode="static-compile")
    resolved = OmniSetupArgs.model_validate_json((tmp_path / "out" / "setup_args.json").read_text())
    assert resolved.ar_post_saturation_mode == "static-compile"


def test_setup_args_document_records_the_resolved_runner_options(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path, seed=4)
    results = runner.run_inference(
        [request],
        tmp_path / "out",
        checkpoint_path="nvidia/Cosmos3-Nano",
        revision="main",
        device="cpu",
        local_files_only=True,
        sample_overrides=OmniSampleOverrides(seed=9),
        pipeline=pipeline,
        keep_going=True,
    )
    assert results[0].status == "success" and pipeline.calls[0]["seed"] == [9]
    text = (tmp_path / "out" / "setup_args.json").read_text()
    document = json.loads(text)
    resolved = OmniSetupArgs.model_validate_json(text)
    assert document == resolved.model_dump(mode="json")
    assert text == resolved.model_dump_json(indent=2)
    assert resolved.checkpoint_path == "nvidia/Cosmos3-Nano"
    assert resolved.config_file == "cosmos_framework/configs/base/config.py"
    assert resolved.experiment == "" and resolved.experiment_overrides == []
    assert resolved.output_dir == tmp_path / "out"
    assert resolved.keep_going is True and resolved.skip_invalid_samples is False
    assert resolved.guardrails is False and resolved.offload_guardrail_models is False
    assert resolved.sample_overrides == OmniSampleOverrides(seed=9)
    assert (resolved.dp_shard_size, resolved.dp_replicate_size, resolved.cp_size, resolved.cfgp_size) == (1, 1, 1, 1)
    assert resolved.sampler == "unipc" and resolved.use_torch_compile is True
    assert resolved.use_cuda_graphs is False and resolved.compiled_region == "all"
    assert resolved.compile_dynamic is True
    assert (tmp_path / "out" / "inference_config.json").is_file()


def test_cli_parses_run_control_flags_and_exit_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out"), "--seed", "9"]
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    assert defaults.keep_going is False and defaults.skip_invalid_samples is False
    options = tyro.cli(runner.InferenceArgs, args=[*argv, "--keep-going", "--skip-invalid-samples"])
    assert options.keep_going is True and options.skip_invalid_samples is True and options.sample.seed == 9

    recorded: dict[str, Any] = {}
    outcomes: list[list[SampleOutputs]] = [
        [SampleOutputs(args={"name": "a"}), SampleOutputs(args={"name": "b"}, status="skip", message="skipped")],
        [SampleOutputs(args={"name": "a"}, status="error", message="boom"), SampleOutputs(args={"name": "b"})],
    ]

    def run_inference(input_paths: list[Path], output_dir: Path, **kwargs: Any) -> list[SampleOutputs]:
        recorded.update(input_paths=input_paths, output_dir=output_dir, **kwargs)
        return outcomes.pop(0)

    monkeypatch.setattr(runner, "run_inference", run_inference)
    monkeypatch.setattr(sys, "argv", ["inference", *argv, "--keep-going", "--skip-invalid-samples"])
    runner.main()  # success and skip receipts exit zero
    assert recorded["input_paths"] == [request] and recorded["output_dir"] == tmp_path / "out"
    assert recorded["keep_going"] is True and recorded["skip_invalid_samples"] is True
    assert recorded["sample_overrides"].seed == 9 and recorded["checkpoint_path"] == "nvidia/Cosmos3-Nano"
    with pytest.raises(SystemExit) as failed:
        runner.main()  # a kept-going run lists its failed samples and exits non-zero
    assert failed.value.code == "a: boom"

    def abort(*args: Any, **kwargs: Any) -> list[SampleOutputs]:
        raise RuntimeError("test decode failure")

    monkeypatch.setattr(runner, "run_inference", abort)
    with pytest.raises(RuntimeError, match="test decode failure"):
        runner.main()  # an aborted run propagates its exception (non-zero exit)


def _function_body(path: Path, name: str) -> list[ast.stmt]:
    tree = ast.parse(path.read_text())
    return next(node.body for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def _repository_root(marker: str) -> Path:
    """The repository holding the original sources the helpers were lifted from: the first parent of this file that
    holds ``marker``."""
    return next(parent for parent in Path(__file__).parents if (parent / marker).is_file())




@pytest.mark.parametrize("per_view_negative", [None, "avoid blur"])
def test_per_view_prompts_preserve_camera_order_metadata_and_independent_output_lists(
    per_view_negative: str | None,
) -> None:
    sample = OmniSampleOverrides(
        prompt="unused global caption",
        negative_prompt="ignored global negative",
        num_outputs=2,
        num_frames=16,
        fps=5,
        duration_template="duration {duration}s",
        resolution_template=None,
    )
    values = sample.model_dump()
    values["per_view_negative_prompt"] = per_view_negative
    values["native_prompt_upsampling"] = False
    request: Any = SimpleNamespace(**values)
    model = SimpleNamespace(input_caption_key="caption")
    result = prompts.get_prompt_sample_data(request, model, h=10, w=20, device="cpu", view_prompts=["front", "rear"])
    assert result["caption"] == [["front\n\nMeta: duration 3s", "rear\n\nMeta: duration 3s"]] * 2
    assert result["caption"][0] is not result["caption"][1]
    if per_view_negative is None:
        assert set(result) == {"caption"}
    else:
        assert result["neg_caption"] == ["avoid blur\n\nMeta: duration 3s"] * 2
    with pytest.raises(ValueError, match="no camera captions"):
        prompts.get_prompt_sample_data(request, model, h=10, w=20, device="cpu", view_prompts=[])


@pytest.mark.parametrize("crf", [None, 28])
def test_video_writer_preserves_pixel_levels_padding_and_encoding_options(
    monkeypatch: pytest.MonkeyPatch, crf: int | None
) -> None:
    pixels = torch.arange(3 * 2 * 3 * 5, dtype=torch.uint8).reshape(3, 2, 3, 5)
    recorded: dict[str, Any] = {}

    def record(handle: Any, value: np.ndarray, format: str, **kwargs: Any) -> None:
        recorded.update(pixels=value, format=format, options=kwargs)

    monkeypatch.setattr(video_writer.imageio, "mimsave", record)
    media._write_video(media._to_writer_uint8(pixels, "c t h w -> t h w c"), io.BytesIO(), fps=24, quality=10, crf=crf)
    expected = np.pad(pixels.permute(1, 2, 3, 0).numpy(), ((0, 0), (0, 1), (0, 1), (0, 0)), mode="edge")
    np.testing.assert_array_equal(recorded["pixels"], expected)
    options = recorded["options"]
    assert options["fps"] == 24 and options["macro_block_size"] == 1
    assert options["ffmpeg_params"][-2:] == ["-s", "6x4"]
    assert ("quality" in options) == (crf is None)
    if crf is not None:
        assert options["ffmpeg_params"][:4] == ["-crf", "28", "-preset", "medium"]




@pytest.mark.parametrize(
    "options",
    [{}, {"fps": 24, "quality": 10}, {"fps": 24, "crf": 28, "preset": "fast", "ffmpeg_params": ["-threads", "1"]}],
)
def test_handler_delegate_and_direct_writer_encode_identical_video(options: dict[str, Any]) -> None:
    # Execute the actual handler method without importing its optional pandas
    # registry. The method's unchanged defaults and forwarding are both tested.
    handler_path = Path(video_writer.__file__).parent / "handlers/imageio_video_handler.py"
    tree = ast.parse(handler_path.read_text())
    method = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "dump_to_fileobj"
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {"write_video": video_writer.write_video}
    exec(compile(module, str(handler_path), "exec"), namespace)
    pixels = np.arange(3 * 9 * 11 * 3, dtype=np.uint8).reshape(3, 9, 11, 3)
    direct, wrapped = io.BytesIO(), io.BytesIO()
    video_writer.write_video(pixels, direct, **options)
    namespace["dump_to_fileobj"](None, pixels, wrapped, **options)
    assert direct.getvalue() == wrapped.getvalue()
    decoded = video_writer.imageio.v3.imread(direct.getvalue(), extension=".mp4")
    assert tuple(decoded.shape) == (3, 10, 12, 3)


@pytest.mark.parametrize("mode,num_frames", [("text2image", 1), ("text2video", 5), ("image2video", 5)])
def test_in_memory_inference_adopts_executor_without_snapshot_or_global_config(
    pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, mode: str, num_frames: int
) -> None:
    del pipeline.snapshot
    monkeypatch.setenv("WORLD_SIZE", "8")
    runner = inferencer.Inferencer.from_executor(pipeline)
    source = torch.arange(3 * 5 * 8 * 8).remainder(256).to(torch.uint8).reshape(1, 3, 5, 8, 8)
    original = source.clone()
    batch = {"caption": ["A red cube.", "Unused"], "video": source}
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    result = runner.generate_batch(
        batch,
        mode=mode,
        seed=[9],
        height=8,
        width=8,
        num_frames=num_frames,
        fps=24,
        caption_key="caption",
        conditioning_key="video",
        use_ema=True,
    )
    assert runner.executor is pipeline
    assert len(result) == 1
    assert pipeline.calls[0]["prompts"] == ["A red cube."]
    assert pipeline.calls[0]["use_ema"] is True
    assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) == cudnn
    assert pipeline.use_system_prompt is False
    assert torch.equal(source, original)
    if mode == "image2video":
        torch.testing.assert_close(pipeline.calls[0]["conditioning_images"][0], source[0, :, 0].float() / 127.5 - 1)
    else:
        assert pipeline.calls[0]["conditioning_images"] == [None]


def test_training_batch_rejects_ambiguous_or_mismatched_conditioning(pipeline: RecordingPipeline) -> None:
    runner = inferencer.Inferencer.from_executor(pipeline)
    for value in ([torch.zeros(3, 5, 7, 8)], [[torch.zeros(3, 8, 8)]], [torch.full((3, 8, 8), 2.0)]):
        with pytest.raises(ValueError):
            runner.generate_batch(
                {"ai_caption": ["A cube."], "video": value},
                mode="image2video",
                seed=[9],
                height=8,
                width=8,
                num_frames=5,
                fps=24,
                conditioning_key="video",
            )
    assert pipeline.calls == []


@pytest.mark.parametrize(
    "metadata", [{"num_vision_items_per_sample": [2, 1]}, {"sample_n_views": torch.tensor([2, 2])}]
)
def test_training_batch_rejects_flattened_multiview_pairing(
    pipeline: RecordingPipeline, metadata: dict[str, Any]
) -> None:
    runner = inferencer.Inferencer.from_executor(pipeline)
    with pytest.raises(ValueError, match="multi-view or multi-item"):
        runner.generate_batch(
            {"ai_caption": ["Sample A", "Sample B"], "video": torch.zeros(3, 3, 5, 8, 8), **metadata},
            mode="image2video",
            seed=[9, 10],
            height=8,
            width=8,
            num_frames=5,
            fps=24,
            conditioning_key="video",
        )
    assert pipeline.calls == []


def test_reasoner_request_maps_sampling_fields_and_seed_and_writes_text(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    request = _request(
        tmp_path,
        model_mode="reasoner",
        prompt="What color is the cube?",
        seed=4,
        num_outputs=2,
        max_new_tokens=8,
        do_sample=True,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.1,
        presence_penalty=0.1,
    )
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls == []
    assert [call["seed"] for call in pipeline.net.calls] == [4, 5]
    call = pipeline.net.calls[0]
    assert call["input_ids"].dtype == torch.long
    assert call["input_ids"].tolist() == [[1, 11, *_text_ids("What color is the cube?")]]
    expected = {
        "max_new_tokens": 8,
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.1,
        "eos_token_id": 2,
        "pad_token_id": 2,
        "return_only_new_tokens": True,
    }
    assert {name: call[name] for name in expected} == expected
    assert not {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "attention_mask"} & set(call)
    for index, result in enumerate(results):
        directory = tmp_path / "out" / "sample" / str(index)
        assert result.status == "success"
        assert result.outputs[0].content == {"reasoner_text": "a blue cube"}
        assert result.outputs[0].files == [directory / "reasoner_text.txt"]
        assert (directory / "reasoner_text.txt").read_text() == "a blue cube"
        saved = json.loads((directory / "sample_outputs.json").read_text())
        assert saved["args"]["seed"] == 4 + index and saved["args"]["model_mode"] == "reasoner"
        assert saved["outputs"][0]["content"] == {"reasoner_text": "a blue cube"}


_REASONER_DEFAULT_MAX_NEW_TOKENS = 1024


@pytest.mark.parametrize("max_new_tokens", [None, 9])
@pytest.mark.parametrize("use_system_prompt", [False, True])
def test_reasoner_defaults_decode_greedily_from_the_verbatim_prompt(
    tmp_path: Path, pipeline: RecordingPipeline, use_system_prompt: bool, max_new_tokens: int | None
) -> None:
    pipeline.snapshot.config["model"]["config"]["vlm_config"]["use_system_prompt"] = use_system_prompt
    pipeline.net.reply = ""
    overrides = {} if max_new_tokens is None else {"max_new_tokens": max_new_tokens}
    expected_limit = _REASONER_DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
    request = _request(tmp_path, model_mode="reasoner", prompt="Describe the scene. ", **overrides)
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    call = pipeline.net.calls[0]
    defaults = {
        "max_new_tokens": expected_limit,
        "do_sample": False,
        "temperature": 1.0,
        "top_k": None,
        "top_p": None,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "seed": None,
    }
    assert {name: call[name] for name in defaults} == defaults
    # The prompt is used verbatim (no resolution/duration metadata); only the
    # model's own system-prompt policy applies, as in the original path.
    system = [10, *_text_ids(_SYSTEM_PROMPT_IMAGE)] if use_system_prompt else []
    assert call["input_ids"].tolist() == [[1, *system, 11, *_text_ids("Describe the scene.")]]
    # An empty generation falls back to the prompt.
    assert result.status == "success"
    assert result.outputs[0].content == {"reasoner_text": "Describe the scene."}
    saved_args = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert saved_args["model_mode"] == "reasoner" and saved_args["max_new_tokens"] == expected_limit


@pytest.mark.parametrize("use_system_prompt", [False, True])
def test_reasoner_custom_system_prompt_reaches_the_tokenizer(
    tmp_path: Path, pipeline: RecordingPipeline, use_system_prompt: bool
) -> None:
    """A request's own ``system_prompt`` is the system message, whatever the model's policy says."""
    pipeline.snapshot.config["model"]["config"]["vlm_config"]["use_system_prompt"] = use_system_prompt
    request = _request(
        tmp_path, model_mode="reasoner", prompt="What color is the cube?", system_prompt="Answer with one word."
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success"
    call = pipeline.net.calls[0]
    assert call["input_ids"].tolist() == [
        [1, 10, *_text_ids("Answer with one word."), 11, *_text_ids("What color is the cube?")]
    ]
    assert json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())["system_prompt"] == (
        "Answer with one word."
    )


_REASONER_DEFAULTS = {
    "max_new_tokens": _REASONER_DEFAULT_MAX_NEW_TOKENS,
    "do_sample": False,
    "temperature": 1.0,
    "top_k": None,
    "top_p": None,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "seed": None,
    "eos_token_id": 2,
    "pad_token_id": 2,
    "return_only_new_tokens": True,
}


def test_reasoner_image_vision_path_conditions_the_decode_on_the_image(
    tmp_path: Path, multimodal: RecordingPipeline
) -> None:
    """The original's image-conditioned reasoner batch (inference.py:_get_reasoner_sample_data, _generate_reasoner_batch)."""
    Image.new("RGBA", (8, 6), (200, 30, 90, 128)).save(tmp_path / "cube.png")
    # The original handed the prompt alone to the model: a request's system_prompt never reached a conditioned prefill.
    request = _request(
        tmp_path, model_mode="reasoner", prompt="Describe.", vision_path="cube.png", system_prompt="One word."
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=multimodal)[0]
    assert result.status == "success" and multimodal.calls == []
    assert len(multimodal.net.calls) == 1
    call = multimodal.net.calls[0]
    # One user turn: the image (opened as RGB) ahead of the verbatim prompt, through the multimodal chat template.
    (conversation,) = multimodal.vlm_processor.conversations
    assert [message["role"] for message in conversation] == ["user"]
    image_item, text_item = conversation[0]["content"]
    assert text_item == {"type": "text", "text": "Describe."}
    assert image_item["type"] == "image" and image_item["image"].mode == "RGB" and image_item["image"].size == (8, 6)
    assert call["input_ids"].tolist() == [[1, 11, 20, *_text_ids("Describe.")]]
    assert call["attention_mask"].tolist() == [[1] * call["input_ids"].shape[1]]
    assert call["pixel_values"].shape == (1, 6, 8, 3)
    assert call["pixel_values"].unique(dim=0).unique(dim=1).unique(dim=2).tolist() == [[[[200, 30, 90]]]]
    assert call["image_grid_thw"].tolist() == [[1, 6, 8]]
    assert not {"pixel_values_videos", "video_grid_thw"} & set(call)
    assert {name: call[name] for name in _REASONER_DEFAULTS} == _REASONER_DEFAULTS
    directory = tmp_path / "out" / "sample"
    assert result.outputs[0].content == {"reasoner_text": "a blue cube"}
    assert (directory / "reasoner_text.txt").read_text() == "a blue cube"
    assert _receipt(directory)["args"]["vision_path"] == str(tmp_path / "cube.png")


def test_prepared_reasoner_batch_conditions_the_decode_on_the_callers_prompt_and_image(
    tmp_path: Path, multimodal: RecordingPipeline
) -> None:
    """The original's prepared reasoner batch (inference.py:_generate_reasoner_batch): the batch's own caption and
    ``reasoner_images`` reach the decode (``reasoner_videos`` is optional there); the sample names no ``vision_path``."""
    owner = inferencer.Inferencer.from_executor(multimodal)
    sample = OmniSampleOverrides(
        name="memory", output_dir=tmp_path / "memory", model_mode=ModelMode.REASONER, prompt="The request's prompt."
    ).build_sample(model_config=owner.settings)
    assert sample.vision_path is None
    image = Image.new("RGB", (8, 6), (200, 30, 90))
    data = {"ai_caption": ["Describe the batch."], "reasoner_images": [image]}
    (result,) = owner.generate_prepared_batch([sample], data)
    assert result.status == "success" and multimodal.calls == []
    (call,) = multimodal.net.calls
    (conversation,) = multimodal.vlm_processor.conversations
    image_item, text_item = conversation[0]["content"]
    assert text_item == {"type": "text", "text": "Describe the batch."}
    assert image_item["type"] == "image" and image_item["image"] is image
    assert call["input_ids"].tolist() == [[1, 11, 20, *_text_ids("Describe the batch.")]]
    assert call["pixel_values"].shape == (1, 6, 8, 3)
    assert call["pixel_values"].unique(dim=0).unique(dim=1).unique(dim=2).tolist() == [[[[200, 30, 90]]]]
    assert not {"pixel_values_videos", "video_grid_thw"} & set(call)
    assert result.outputs[0].content == {"reasoner_text": "a blue cube"}
    assert (tmp_path / "memory" / "reasoner_text.txt").read_text() == "a blue cube"
    assert data == {"ai_caption": ["Describe the batch."], "reasoner_images": [image]}  # the caller's dict


def test_prepared_reasoner_batch_generates_every_sample(tmp_path: Path, multimodal: RecordingPipeline) -> None:
    """The original's prepared reasoner batch holds several samples (inference.py:_generate_reasoner_batch); each one is
    decoded with its own caption and image and writes its own text."""
    owner = inferencer.Inferencer.from_executor(multimodal)
    samples = [
        OmniSampleOverrides(
            name=name, output_dir=tmp_path / name, model_mode=ModelMode.REASONER, prompt="The request's prompt."
        ).build_sample(model_config=owner.settings)
        for name in ("first", "second")
    ]
    images = [Image.new("RGB", (8, 6), (200, 30, 90)), Image.new("RGB", (8, 6), (10, 220, 40))]
    data = {"ai_caption": ["Describe the first.", "Describe the second."], "reasoner_images": images}
    results = owner.generate_prepared_batch(samples, data)
    assert [(result.name, result.status) for result in results] == [("first", "success"), ("second", "success")]
    assert multimodal.calls == []
    first, second = multimodal.vlm_processor.conversations
    assert [conversation[0]["content"][1]["text"] for conversation in (first, second)] == data["ai_caption"]
    assert first[0]["content"][0]["image"] is images[0] and second[0]["content"][0]["image"] is images[1]
    assert [call["pixel_values"][0, 0, 0].tolist() for call in multimodal.net.calls] == [[200, 30, 90], [10, 220, 40]]
    for name in ("first", "second"):
        assert (tmp_path / name / "reasoner_text.txt").read_text() == "a blue cube"


def test_reasoner_video_vision_path_conditions_the_decode_on_the_sampled_frames(
    tmp_path: Path, multimodal: RecordingPipeline
) -> None:
    """The original's video-conditioned reasoner batch: frames sampled toward ``video_fps`` (_decode_reasoner_video)."""
    import torchvision.io

    # 12 frames at 4 fps, frame i a flat gray of level 20 * i: the decoded level names the source frame.
    levels = torch.arange(12, dtype=torch.uint8) * 20  # [12]
    torchvision.io.write_video(str(tmp_path / "clip.mp4"), levels.view(12, 1, 1, 1).expand(12, 16, 16, 3), fps=4)
    request = _request(
        tmp_path,
        model_mode="reasoner",
        prompt="Describe.",
        vision_path="clip.mp4",
        video_fps=2.0,
        seed=7,
        max_new_tokens=8,
        do_sample=True,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.1,
        presence_penalty=0.1,
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=multimodal)[0]
    assert result.status == "success" and multimodal.calls == []
    assert len(multimodal.net.calls) == 1
    call = multimodal.net.calls[0]
    (conversation,) = multimodal.vlm_processor.conversations
    video_item, text_item = conversation[0]["content"]
    assert text_item == {"type": "text", "text": "Describe."}
    # smart_nframes: 12 frames / 4 fps * 2 fps = 6 frames, uniformly spaced over the clip, at 6 / 12 * 4 = 2 fps.
    assert video_item["type"] == "video" and video_item["fps"] == 2.0 and len(video_item["video"]) == 6
    assert call["input_ids"].tolist() == [[1, 11, 21, *_text_ids("Describe.")]]
    assert call["video_grid_thw"].tolist() == [[6, 16, 16]]
    decoded_levels = call["pixel_values_videos"].float().mean(dim=(1, 2, 3)) / 20  # [6]
    assert decoded_levels.round().int().tolist() == [0, 2, 4, 7, 9, 11]
    assert not {"pixel_values", "image_grid_thw"} & set(call)
    expected = {
        **_REASONER_DEFAULTS,
        "max_new_tokens": 8,
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.1,
        "seed": 7,
    }
    assert {name: call[name] for name in expected} == expected
    assert (tmp_path / "out" / "sample" / "reasoner_text.txt").read_text() == "a blue cube"


def test_reasoner_vision_path_without_the_multimodal_processor_fails_like_the_original(
    tmp_path: Path, multimodal: RecordingPipeline
) -> None:
    """A model loaded without its visual tower carries no multimodal processor: the original's text-only error."""
    del multimodal.vlm_processor  # the loader binds one only with the tower
    Image.new("RGB", (8, 8)).save(tmp_path / "cube.png")
    request = _request(tmp_path, model_mode="reasoner", prompt="Describe.", vision_path="cube.png")
    with pytest.raises(ValueError, match="Error generating sample 'sample': generate_reasoner_text") as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=multimodal)
    assert isinstance(aborted.value.__cause__, RuntimeError)
    assert str(aborted.value).endswith("the live VLM is configured as text-only.")
    assert multimodal.net.calls == [] and multimodal.calls == []


def test_reasoner_rejects_vision_conditioning_indexes(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "cube.png")
    request = _request(
        tmp_path, model_mode="reasoner", prompt="Describe.", vision_path="cube.png", condition_frame_indexes_vision=[0]
    )
    with pytest.raises(ValueError, match="Resolved conditioning must be empty"):
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert pipeline.net.calls == [] and pipeline.calls == []


def test_vision_requests_never_reach_reasoner_generation(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inferencer, "_save_vision", lambda video, path, **kwargs: [path])
    results = runner.run_inference([_request(tmp_path, num_frames=25, seed=3)], tmp_path / "out", pipeline=pipeline)
    assert results[0].status == "success"
    assert pipeline.net.calls == [] and len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert call["seed"] == [3] and call["num_frames"] == 25 and call["prompts"][0].startswith("A red cube.")
    assert results[0].outputs[0].files == [tmp_path / "out" / "sample" / "vision.mp4"]


class _CountingReasonerLM(torch.nn.Module):
    """Tiny stand-in for the reasoner tower: logits favor ``last token + 1``."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.model = SimpleNamespace(layers=[None, None], reasoner_forward=self.reasoner_forward)
        self.lm_head = torch.nn.Identity()

    def reasoner_forward(self, input_ids: torch.Tensor, *, cache: Any, position_ids: Any = None) -> torch.Tensor:
        # input_ids: [B,T]; returns [B,T,V]
        return 2.0 * torch.nn.functional.one_hot((input_ids + 1) % self.vocab_size, self.vocab_size).float()


class _AsciiTokenizer:
    """Code-point tokenizer inside the tiny vocabulary; EOS is ``{`` (the id after ``z``)."""

    eos_token_id = ord("{")
    pad_token_id = None

    def apply_chat_template(self, conversation: list[dict[str, str]], **kwargs: Any) -> list[int]:
        return [ord(character) for message in conversation for character in message["content"]]

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        return "".join(chr(index) for index in ids if index != self.eos_token_id)


class _ExecutorWithPipeline:
    """Mirror the shared executor's surface: its pipeline is reached through ``executor.pipeline``."""

    def __init__(self, pipeline: RecordingPipeline) -> None:
        self.pipeline = pipeline
        self.snapshot = pipeline.snapshot
        self.device = pipeline.device
        self.dtype = pipeline.dtype

    @property
    def use_system_prompt(self) -> bool:
        return self.pipeline.use_system_prompt

    @use_system_prompt.setter
    def use_system_prompt(self, value: bool) -> None:
        self.pipeline.use_system_prompt = value

    def generate(self, prompts: list[str], **kwargs: Any) -> list[torch.Tensor]:
        raise AssertionError("Reasoner requests must not sample vision")


def test_reasoner_runner_drives_the_real_decode_loop_on_cpu(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shared decode loop synchronizes CUDA unconditionally; there is no device here.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    language_model = _CountingReasonerLM(vocab_size=128)
    language_model.generate_reasoner_text = MethodType(generate_qwen3_vl_reasoner_text, language_model)
    network = SimpleNamespace(language_model=language_model)
    network.generate_reasoner_text = MethodType(mot_manifest.generate_reasoner_text, network)
    pipeline.net = network
    pipeline.text_tokenizer = _AsciiTokenizer()
    pipeline.special_tokens = {"eos_token_id": ord("{")}
    executor = _ExecutorWithPipeline(pipeline)

    def reasoner_text(name: str, **fields: Any) -> str:
        request = _request(tmp_path, model_mode="reasoner", **fields)
        result = runner.run_inference([request], tmp_path / name, pipeline=executor)[0]
        assert result.status == "success", result.message
        assert (tmp_path / name / "sample" / "reasoner_text.txt").read_text() == result.outputs[0].content[
            "reasoner_text"
        ]
        return result.outputs[0].content["reasoner_text"]

    # Greedy decoding counts up from the last prompt token for max_new_tokens.
    assert reasoner_text("greedy", prompt="Count: a", max_new_tokens=8) == "bcdefghi"
    # EOS ends generation early and is stripped from the text.
    assert reasoner_text("stops", prompt="Count: x", max_new_tokens=8) == "yz"
    # An immediate EOS yields an empty generation, which falls back to the prompt.
    assert reasoner_text("empty", prompt="Count: z", max_new_tokens=8) == "Count: z"
    # Seeded sampling through the real sampler and penalties is reproducible per seed.
    sampled = {
        "prompt": "Count: a",
        "max_new_tokens": 12,
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 5,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.1,
        "seed": 7,
    }
    assert reasoner_text("first", **sampled) == reasoner_text("second", **sampled)


class ScriptedGuardrail(ContentSafetyGuardrail):
    """Real safety model with a scripted verdict; records every input it is given."""

    def __init__(self, verdict: Callable[[Any], tuple[bool, str]]) -> None:
        self.seen: list[Any] = []
        self.verdict = verdict

    def is_safe(self, value: Any) -> tuple[bool, str]:  # the runner passes the input positionally
        self.seen.append(value if isinstance(value, str) else np.array(value, copy=True))
        return self.verdict(value)


class RecordingBlur(PostprocessingGuardrail):
    """Face-blur stand-in: records the frames it receives and returns a visibly different output."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def postprocess(self, frames: np.ndarray) -> np.ndarray:
        self.seen.append(frames.copy())
        return np.full_like(frames, 255)


class FakeGuardrails:
    """Replace the runner factory with real ``GuardrailRunner`` orchestration over scripted models."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *, blocked_text: str | None = None, block_video: bool = False
    ) -> None:
        self.calls: list[dict[str, bool]] = []
        self.text = ScriptedGuardrail(
            lambda text: (
                (False, f"scripted text block: {text}")
                if blocked_text is not None and blocked_text in text
                else (True, "")
            )
        )
        self.video = ScriptedGuardrail(lambda frames: (not block_video, "scripted video block"))
        self.blur = RecordingBlur()

        def create(**options: bool) -> inferencer.GuardrailRunners:
            self.calls.append(options)
            return inferencer.GuardrailRunners(
                text=GuardrailRunner(safety_models=[self.text]),
                video=GuardrailRunner(safety_models=[self.video], postprocessors=[self.blur]),
            )

        monkeypatch.setattr(inferencer.GuardrailRunners, "create", create)


_GUARDRAIL_OPTIONS = ("guardrails", "offload_guardrail_models")


def test_guardrails_off_never_builds_runners(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inferencer.GuardrailRunners, "create", lambda **options: pytest.fail("guardrails are off"))
    result = runner.run_inference([_request(tmp_path, seed=4)], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success" and _receipt(tmp_path / "out" / "sample")["status"] == "success"
    document = json.loads((tmp_path / "out" / "setup_args.json").read_text())
    assert [document[name] for name in _GUARDRAIL_OPTIONS] == [False, False]


def test_text_guardrail_rejects_the_caption_handed_to_the_model(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGuardrails(monkeypatch, blocked_text="red")
    request = _request(tmp_path, seed=4)
    with pytest.raises(ValueError) as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline, guardrails=True)
    directory = tmp_path / "out" / "sample"
    # The original's abort form: a ValueError naming the sample, chained from the GuardrailBlockedError.
    blocked = aborted.value.__cause__
    assert isinstance(blocked, inferencer.GuardrailBlockedError)
    assert (blocked.stage, blocked.sample_name) == ("text_guardrail", str(directory))
    assert str(aborted.value) == f"Error generating sample 'sample': Guardrail blocked prompt '{directory}'"
    assert fake.calls == [{"offload_guardrail_models": False}]
    # The checked string is exactly the formatted caption the model received (original
    # order: the check runs after sampling and before anything is saved).
    assert (
        fake.text.seen
        == pipeline.calls[0]["prompts"]
        == [
            (
                "A red cube. This image is of 256x256 resolution."
                if _PUBLIC_INFERENCE_CAPTIONS
                else "A red cube.\n\nMeta: This image is of 256x256 resolution."
            )
        ]
    )
    assert fake.video.seen == [] and fake.blur.seen == [] and not (directory / "vision.jpg").exists()
    receipt = _receipt(directory)
    assert receipt["status"] == "error" and "GuardrailBlockedError" in receipt["stack_trace"]
    # The message names the sample, never the prompt.
    assert receipt["message"] == f"Error generating sample 'sample': Guardrail blocked prompt '{directory}'"
    assert "red cube" not in receipt["message"]


def test_guardrail_block_follows_keep_going_and_runners_load_once_per_option_set(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGuardrails(monkeypatch, blocked_text="red")
    path = _requests(
        tmp_path,
        {"name": "red", "prompt": "A red cube.", "num_frames": 1, "seed": 4},
        {"name": "blue", "prompt": "A blue cube.", "num_frames": 1, "seed": 5},
    )
    standalone = inferencer.Inferencer(executor=pipeline)
    with pytest.raises(
        ValueError, match=re.escape("Error generating sample 'red': Guardrail blocked prompt")
    ) as aborted:
        standalone.run([path], tmp_path / "abort", guardrails=True)
    assert isinstance(aborted.value.__cause__, inferencer.GuardrailBlockedError)
    # The run stops at the rejection: the second sample is never prepared or generated.
    assert [call["seed"] for call in pipeline.calls] == [[4]] and not (tmp_path / "abort" / "blue").exists()
    assert _receipt(tmp_path / "abort" / "red")["status"] == "error"

    results = standalone.run([path], tmp_path / "out", guardrails=True, keep_going=True)
    assert [(result.name, result.status) for result in results] == [("red", "error"), ("blue", "success")]
    assert [call["seed"] for call in pipeline.calls] == [[4], [4], [5]]
    assert fake.text.seen[-1] == (
        "A blue cube. This image is of 256x256 resolution."
        if _PUBLIC_INFERENCE_CAPTIONS
        else "A blue cube.\n\nMeta: This image is of 256x256 resolution."
    )
    assert results[1].outputs[0].files == [tmp_path / "out" / "blue" / "vision.jpg"]
    # Same options on the same Inferencer: the guardrail models were loaded once.
    assert len(fake.calls) == 1

    # A different option set on the same instance loads them once more.
    offloaded = standalone.run(
        [path], tmp_path / "offload", guardrails=True, keep_going=True, offload_guardrail_models=True
    )
    assert [(result.name, result.status) for result in offloaded] == [("red", "error"), ("blue", "success")]
    assert fake.calls == [{"offload_guardrail_models": False}, {"offload_guardrail_models": True}]
    document = json.loads((tmp_path / "offload" / "setup_args.json").read_text())
    assert [document[name] for name in _GUARDRAIL_OPTIONS] == [True, True]

    # Guardrails off on the same instance: no check runs.
    checked = len(fake.text.seen)
    assert [result.status for result in standalone.run([path], tmp_path / "off")] == ["success", "success"]
    assert len(fake.text.seen) == checked


@pytest.mark.parametrize("num_frames", [1, 5])
def test_face_blur_postprocess_sees_the_decoded_frames_and_its_output_is_saved(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, num_frames: int
) -> None:
    fake = FakeGuardrails(monkeypatch)
    saved: list[torch.Tensor] = []
    save_vision = inferencer._save_vision

    def capture(video: torch.Tensor, path: Path, **kwargs: Any) -> list[Path]:
        saved.append(video.clone())
        return save_vision(video, path, **kwargs) if num_frames == 1 else [path]

    monkeypatch.setattr(inferencer, "_save_vision", capture)
    request = _request(tmp_path, seed=4, num_frames=num_frames)
    result = runner.run_inference(
        [request], tmp_path / "out", pipeline=pipeline, guardrails=True, offload_guardrail_models=True
    )[0]
    assert result.status == "success"
    assert fake.calls == [{"offload_guardrail_models": True}]
    call = pipeline.calls[0]
    assert fake.text.seen == call["prompts"]
    # The decoded [C,T,H,W] frames (0.5 everywhere) reach the video stage as uint8 [T,H,W,C].
    frames = fake.blur.seen[0]
    assert frames.shape == (num_frames, call["height"], call["width"], 3) and frames.dtype == np.uint8
    assert frames.min() == frames.max() == 127
    np.testing.assert_array_equal(fake.video.seen[0], frames)
    # What is saved is the blur filter's output, back in the pipeline dtype and [0, 1] range.
    assert saved[0].dtype == torch.bfloat16
    assert tuple(saved[0].shape) == (3, num_frames, call["height"], call["width"])
    assert saved[0].min() == saved[0].max() == 1
    if num_frames == 1:
        with Image.open(tmp_path / "out" / "sample" / "vision.jpg") as picture:
            assert np.asarray(picture).min() == 255


def test_video_guardrail_block_writes_a_video_rejection_receipt(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGuardrails(monkeypatch, block_video=True)
    request = _request(tmp_path, seed=4)
    directory = tmp_path / "out" / "sample"
    reason = f"Guardrail blocked video '{directory}': SCRIPTEDGUARDRAIL: scripted video block"
    with pytest.raises(ValueError, match=re.escape(f"Error generating sample 'sample': {reason}")) as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline, guardrails=True)
    assert isinstance(aborted.value.__cause__, inferencer.GuardrailBlockedError)
    # The text stage passed and the safety check saw the frames; the blur filter and the disk were never reached.
    assert fake.text.seen == pipeline.calls[0]["prompts"] and len(fake.video.seen) == 1
    assert fake.blur.seen == [] and not (directory / "vision.jpg").exists()
    receipt = _receipt(directory)
    assert receipt["message"] == f"Error generating sample 'sample': {reason}"

    # With keep_going the video block is recorded and the run completes.
    kept = tmp_path / "kept" / "sample"
    results = runner.run_inference([request], tmp_path / "kept", pipeline=pipeline, guardrails=True, keep_going=True)
    expected = (
        f"Error generating sample 'sample': Guardrail blocked video '{kept}': SCRIPTEDGUARDRAIL: scripted video block"
    )
    assert (results[0].status, results[0].message) == ("error", expected) and _receipt(kept)["message"] == expected


def test_reasoner_guardrail_checks_the_verbatim_prompt_and_the_generated_text(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, model_mode="reasoner", prompt="What color is the cube?", seed=4)
    # The generated text ("a blue cube") is rejected after generation and before it is written.
    fake = FakeGuardrails(monkeypatch, blocked_text="blue")
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, guardrails=True, keep_going=True)
    directory = tmp_path / "out" / "sample"
    assert fake.text.seen == ["What color is the cube?", "a blue cube"]
    assert len(pipeline.net.calls) == 1 and pipeline.calls == []
    expected = f"Error generating sample 'sample': Guardrail blocked prompt '{directory}'"
    assert (results[0].status, results[0].message) == ("error", expected)
    assert not (directory / "reasoner_text.txt").exists() and _receipt(directory)["message"] == results[0].message
    # A rejected prompt never reaches generation; reasoner output has no video stage.
    fake = FakeGuardrails(monkeypatch, blocked_text="color")
    blocked_dir = tmp_path / "blocked" / "sample"
    with pytest.raises(ValueError, match=re.escape(f"Guardrail blocked prompt '{blocked_dir}'")) as aborted:
        runner.run_inference([request], tmp_path / "blocked", pipeline=pipeline, guardrails=True)
    assert isinstance(aborted.value.__cause__, inferencer.GuardrailBlockedError)
    assert fake.text.seen == ["What color is the cube?"] and len(pipeline.net.calls) == 1
    assert fake.video.seen == [] and fake.blur.seen == []
    # A passing reasoner sample is written as before.
    fake = FakeGuardrails(monkeypatch)
    result = runner.run_inference([request], tmp_path / "pass", pipeline=pipeline, guardrails=True)[0]
    assert result.status == "success" and result.outputs[0].content == {"reasoner_text": "a blue cube"}
    assert fake.text.seen == ["What color is the cube?", "a blue cube"]


def test_guardrail_runtime_errors_are_logged_and_treated_as_passed(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference.services.guardrails.qwen3guard.qwen3guard import Qwen3Guard

    # The real classifier wrapper without its weights: only the error policy of ``is_safe`` is exercised.
    guard = Qwen3Guard.__new__(Qwen3Guard)
    # the mother's Qwen3Guard (main f1e616f3832) stores the strict option in __init__; the bare instance pins the default
    guard.raise_on_error = False

    def exploding(prompt: str) -> tuple[bool, str]:
        raise RuntimeError("classifier exploded")

    guard.extract_label_and_categories = exploding
    monkeypatch.setattr(
        inferencer.GuardrailRunners,
        "create",
        lambda **options: inferencer.GuardrailRunners(
            text=GuardrailRunner(safety_models=[guard]), video=GuardrailRunner()
        ),
    )
    request = _request(tmp_path, seed=4)
    # Not strict (raise_on_error False, the default): the failed check is logged and treated as passed.
    assert guard.is_safe("x") == (True, "Unexpected error occurred when running Qwen3Guard guardrail.")
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, guardrails=True)[0]
    assert result.status == "success" and (tmp_path / "out" / "sample" / "vision.jpg").is_file()


def test_guardrail_runner_factory_composes_the_original_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.inference.services.guardrails import presets
    from cosmos_framework.inference.services.guardrails.blocklist import blocklist
    from cosmos_framework.inference.services.guardrails.qwen3guard import qwen3guard

    built: list[tuple[str, dict[str, Any]]] = []

    def stub(name: str, base: type) -> type:
        def __init__(self: Any, **options: Any) -> None:
            built.append((name, options))

        return type(name, (base,), {"__init__": __init__})

    stubs = {
        "Blocklist": stub("Blocklist", ContentSafetyGuardrail),
        "Qwen3Guard": stub("Qwen3Guard", ContentSafetyGuardrail),
        "RetinaFaceFilter": stub("RetinaFaceFilter", PostprocessingGuardrail),
    }
    for module in (blocklist, presets):
        monkeypatch.setattr(module, "Blocklist", stubs["Blocklist"])
    for module in (qwen3guard, presets):
        monkeypatch.setattr(module, "Qwen3Guard", stubs["Qwen3Guard"])
    # The video preset imports the face-blur module only when it runs, and that module needs
    # the optional ``retinaface`` package (absent on the CPU CI image): stand in for the module
    # itself so the composition is asserted without importing it.
    face_blur_filter = ModuleType(
        "cosmos_framework.inference.services.guardrails.face_blur_filter.face_blur_filter"
    )
    face_blur_filter.RetinaFaceFilter = stubs["RetinaFaceFilter"]
    monkeypatch.setitem(sys.modules, face_blur_filter.__name__, face_blur_filter)

    runners = inferencer.GuardrailRunners.create(offload_guardrail_models=True)

    # Text: Blocklist + Qwen3Guard; video: no content classifier in this release, RetinaFace
    # face blur as the postprocessor. Offload reaches both models.
    assert built == [
        ("Blocklist", {}),
        ("Qwen3Guard", {"offload_model_to_cpu": True}),
        ("RetinaFaceFilter", {"offload_model_to_cpu": True}),
    ]
    assert [type(model).__name__ for model in runners.text.safety_models] == ["Blocklist", "Qwen3Guard"]
    assert runners.video.safety_models == []
    assert [type(model).__name__ for model in runners.video.postprocessors] == ["RetinaFaceFilter"]


def test_blocklist_rejects_a_blocked_word_end_to_end(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference.services.guardrails.blocklist.blocklist import Blocklist

    # A real Blocklist over a one-word list, built in memory (``from_lists``): the checkpoint download and nltk
    # data of ``__init__`` are bypassed, and the censor stage (the first check of ``is_safe``) decides before any
    # lemmatization.
    blocklist = Blocklist.from_lists(["cube"])
    monkeypatch.setattr(
        inferencer.GuardrailRunners,
        "create",
        lambda **options: inferencer.GuardrailRunners(
            text=GuardrailRunner(safety_models=[blocklist]), video=GuardrailRunner()
        ),
    )
    request = _request(tmp_path, seed=4)
    directory = tmp_path / "out" / "sample"
    with pytest.raises(ValueError, match=re.escape(f"Guardrail blocked prompt '{directory}'")) as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline, guardrails=True)
    assert isinstance(aborted.value.__cause__, inferencer.GuardrailBlockedError)
    safe, reason = blocklist.is_safe(pipeline.calls[0]["prompts"][0])
    assert safe is False and reason.startswith("Prompt blocked by censorship")
    receipt = _receipt(directory)
    assert receipt["status"] == "error" and "cube" not in receipt["message"]
    assert not (directory / "vision.jpg").exists()


def test_cli_parses_guardrail_flags_and_forwards_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    default_guardrails = False
    default_guardrails = True
    assert [getattr(defaults, name) for name in _GUARDRAIL_OPTIONS] == [default_guardrails, False]
    assert tyro.cli(runner.InferenceArgs, args=[*argv, "--no-guardrails"]).guardrails is False
    flags = ["--guardrails", "--offload-guardrail-models"]
    options = tyro.cli(runner.InferenceArgs, args=[*argv, *flags])
    assert [getattr(options, name) for name in _GUARDRAIL_OPTIONS] == [True, True]
    # Strict guardrail error accounting is deferred (see ``GuardrailRunners.create``).
    with pytest.raises(SystemExit):
        tyro.cli(runner.InferenceArgs, args=[*argv, "--strict-guardrail-errors"], console_outputs=False)

    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda input_paths, output_dir, **kwargs: recorded.update(kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, *flags])
    runner.main()
    assert {name: recorded[name] for name in _GUARDRAIL_OPTIONS} == dict.fromkeys(_GUARDRAIL_OPTIONS, True)


def test_cli_parses_experiment_flags_and_forwards_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Both options carry the original ConfigOverrides annotation (``Training[...]``): visible
    # under COSMOS_TRAINING and suppressed from the CLI otherwise, exactly like the legacy entry.
    runner_hints = get_type_hints(runner.InferenceArgs, include_extras=True)
    overrides_hints = get_type_hints(ConfigOverrides, include_extras=True)
    assert runner_hints["experiment"] == overrides_hints["experiment"]
    assert runner_hints["experiment_overrides"] == overrides_hints["experiment_overrides"]

    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    flags = ["--experiment", "my_experiment", "--experiment-overrides", "[a=1,b=2]", "c=3"]
    if not TRAINING:
        with pytest.raises(SystemExit):
            tyro.cli(runner.InferenceArgs, args=[*argv, *flags], console_outputs=False)
        return
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    assert defaults.experiment == "" and defaults.experiment_overrides == []
    options = tyro.cli(runner.InferenceArgs, args=[*argv, *flags])
    # The bracketed legacy form stays one entry here; the config route expands it.
    assert options.experiment == "my_experiment" and options.experiment_overrides == ["[a=1,b=2]", "c=3"]

    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda input_paths, output_dir, **kwargs: recorded.update(kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, *flags])
    runner.main()
    assert recorded["experiment"] == "my_experiment" and recorded["experiment_overrides"] == ["[a=1,b=2]", "c=3"]


# The fresh interpreter imports torch and the inference stack; budget it like the other subprocess tests.
@pytest.mark.timeout(240)
def test_cli_hides_experiment_flags_without_cosmos_training(tmp_path: Path) -> None:
    code = """
import contextlib
import io
import tyro
from cosmos_framework.inference.runner import InferenceArgs
argv = ["-i", "request.json", "-o", "out"]
assert tyro.cli(InferenceArgs, args=argv).experiment_overrides == []
help_text = io.StringIO()
with contextlib.redirect_stdout(help_text), contextlib.suppress(SystemExit):
    tyro.cli(InferenceArgs, args=[*argv, "--help"])
assert "--experiment" not in help_text.getvalue(), help_text.getvalue()
try:
    tyro.cli(InferenceArgs, args=[*argv, "--experiment", "my_experiment"], console_outputs=False)
except SystemExit:
    print("hidden")
else:
    raise AssertionError("--experiment must be suppressed without COSMOS_TRAINING")
"""
    # COSMOS_INTERNAL=1 in the parent would turn TRAINING back on in the child (flags.py); pin both.
    env = {
        **os.environ,
        "COSMOS_TRAINING": "0",
        "COSMOS_INTERNAL": "0",
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
    }
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0 and result.stdout.strip().endswith("hidden"), result.stdout + result.stderr


# ---- RF-031-a step 1: same-sample multi-rank inference above the executor ----


def _resolve(monkeypatch: pytest.MonkeyPatch, world_size: str | None, **overrides: Any) -> tuple[int, int, int]:
    if world_size is None:
        monkeypatch.delenv("WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("WORLD_SIZE", world_size)
    options: dict[str, Any] = {
        "checkpoint_path": "nvidia/Cosmos3-Nano",
        "parallelism_preset": "latency",
        "dp_shard_size": 0,
        "cp_size": 0,
        "cfgp_size": 0,
        "model_memory_bytes": None,
    }
    return inferencer._resolve_parallelism(**{**options, **overrides})


@pytest.mark.parametrize(
    "world_size,overrides,expected",
    [
        (None, {}, (1, 1, 1)),
        ("1", {}, (1, 1, 1)),
        ("2", {}, (1, 1, 2)),
        ("4", {}, (1, 2, 2)),
        ("8", {}, (1, 4, 2)),
        # Without WORLD_SIZE the original validation is skipped and FSDP is clamped to the single rank.
        (None, {"dp_shard_size": 2}, (1, 1, 1)),
        # RF-031-b: throughput keeps cp = cfgp = 1 and the world forms one replica per rank (the step-1
        # single-replica gate is gone; FSDP stays 1 without CUDA).
        ("4", {"parallelism_preset": "throughput"}, (1, 1, 1)),
        ("3", {}, "cp_size(1) * cfgp_size(2) must divide WORLD_SIZE(3)"),
        ("2", {"cp_size": 4}, "cp_size(4) * cfgp_size(2) must be <= WORLD_SIZE(2)"),
        ("4", {"dp_shard_size": 3}, "dp_shard_size(3) * dp_replicate_size(1) must divide WORLD_SIZE(4)"),
        ("4", {"dp_shard_size": 8}, "dp_shard_size(8) * dp_replicate_size(1) must be <= WORLD_SIZE(4)"),
        # Range errors come from the original request schema (pydantic), surfaced as ValueError.
        ("4", {"cfgp_size": 3}, "cfgp_size"),
        ("4", {"cp_size": 33}, "cp_size"),
        ("4", {"dp_shard_size": -1}, "dp_shard_size"),
        ("4", {"parallelism_preset": "fast"}, "parallelism_preset"),
    ],
)
def test_parallelism_resolution_follows_the_original_preset_and_validation(
    monkeypatch: pytest.MonkeyPatch, world_size: str | None, overrides: dict[str, Any], expected: Any
) -> None:
    # No CUDA device here: the automatic FSDP estimate is skipped and the device memory is never queried.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(inferencer, "_get_device_memory_bytes", lambda: pytest.fail("no device memory query on CPU"))
    if isinstance(expected, tuple):
        assert _resolve(monkeypatch, world_size, **overrides) == expected
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            _resolve(monkeypatch, world_size, **overrides)


@pytest.mark.parametrize(
    "world_size,cuda,expected",
    [
        ("4", True, (2, 2, 2)),
        ("4", False, (1, 2, 2)),
        # The original quirk: a single torchrun rank is validated and rejected, not clamped.
        ("1", True, "dp_shard_size(2) * dp_replicate_size(1) must be <= WORLD_SIZE(1)"),
        (None, True, (1, 1, 1)),
    ],
    ids=["W4-cuda", "W4-cpu", "W1-cuda-rejected", "unset-cuda-clamped"],
)
def test_automatic_fsdp_follows_the_original_memory_estimate(
    monkeypatch: pytest.MonkeyPatch, world_size: str | None, cuda: bool, expected: Any
) -> None:
    super_bytes = inferencer._model_memory_bytes("nvidia/Cosmos3-Super")
    assert super_bytes == inferencer._model_memory_bytes("Cosmos3-Super") == 128 * 10**9
    assert inferencer._model_memory_bytes("nvidia/Cosmos3-Nano") == 32 * 10**9
    assert inferencer._model_memory_bytes("nvidia/Cosmos3-Edge") == 8 * 10**9
    assert inferencer._model_memory_bytes("/tmp/snapshot") is None and inferencer._model_memory_bytes("org/x") is None
    # The original estimate: ceil(128e9 / 80 GiB / 0.75) = 2 shards for a Super-sized checkpoint.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(inferencer, "_get_device_memory_bytes", lambda: 80 * 2**30)
    if isinstance(expected, tuple):
        assert _resolve(monkeypatch, world_size, model_memory_bytes=super_bytes) == expected
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            _resolve(monkeypatch, world_size, model_memory_bytes=super_bytes)


def test_invalid_parallelism_fails_before_any_write_or_load(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "3")
    monkeypatch.setattr(
        loading_pipeline, "load_mot_inference", lambda *args, **kwargs: pytest.fail("no model may be loaded")
    )
    monkeypatch.setattr(inferencer, "_init_distributed", lambda: pytest.fail("no process group may be created"))
    with pytest.raises(ValueError, match=re.escape("cp_size(1) * cfgp_size(2) must divide WORLD_SIZE(3)")):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline)
    # Automatic CFG on a cold run may use a provisional serial mesh. The process group must exist
    # before reading requests to accept or reject it, but the snapshot and loader stay untouched.
    monkeypatch.setattr(inferencer, "_init_distributed", lambda: None)
    monkeypatch.setattr(
        inferencer.DiffusersSnapshot,
        "from_pretrained",
        lambda *args, **kwargs: pytest.fail("no snapshot may be loaded"),
    )
    with pytest.raises(ValueError, match="must divide"):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", checkpoint_path="not-loaded")
    assert pipeline.calls == [] and not (tmp_path / "out").exists()


def test_indexed_device_is_rejected_under_torchrun(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(inferencer, "_init_distributed", lambda: pytest.fail("no process group may be created"))
    with pytest.raises(ValueError, match="pass --device cuda; the local rank selects the GPU"):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, device="cuda:0")
    assert pipeline.calls == [] and not (tmp_path / "out").exists()


def test_run_loads_the_visual_tower_with_every_publication_that_bundles_it(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The original built the tower with every Nano / Super load, whatever the first request was; so does the route."""
    import dataclasses

    medium = {"model_mode": "reasoner", "prompt": "Describe.", "vision_path": "frame.png"}
    native_i2v = {"model_mode": "image2video", "num_frames": 5, "vision_path": "frame.png", "prompt_upsampling": True}
    nano = dataclasses.replace(
        multimodal.snapshot,
        transformer={**multimodal.snapshot.transformer, "model_type": "qwen3_vl_text"},
        weight_map={"visual.patch_embed.proj.weight": "vision_encoder/model.safetensors"},
    )
    towerless = dataclasses.replace(nano, weight_map={"proj_in.weight": "transformer/model.safetensors"})
    monkeypatch.delenv("PROMPT_UPSAMPLER_ENDPOINT_URL", raising=False)
    multimodal.net.reply = '```json\n{"temporal_caption": "a cube spins"}\n```'

    def include_visual(snapshot: DiffusersSnapshot, name: str, **fields: Any) -> bool:
        loads: list[dict[str, Any]] = []
        multimodal.snapshot = snapshot
        monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: snapshot)
        monkeypatch.setattr(
            loading_pipeline, "load_mot_inference", lambda source, **kwargs: loads.append(kwargs) or multimodal
        )
        (tmp_path / name).mkdir()
        Image.new("RGB", (64, 64)).save(tmp_path / name / "frame.png")
        standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
        (result,) = standalone.run([_request(tmp_path / name, **fields)], tmp_path / name / "out")
        assert result.status == "success" and len(loads) == 1
        # A load without the tower is the pre-existing call: the keyword is absent, never False.
        assert loads[0].get("include_visual", True) is True
        return "include_visual" in loads[0]

    assert include_visual(nano, "reasoner-medium", **medium)
    assert include_visual(nano, "native-i2v", **native_i2v)
    assert include_visual(nano, "reasoner-text", model_mode="reasoner", prompt="Describe.")
    assert include_visual(nano, "t2i", prompt_upsampling=True)
    assert include_visual(nano, "i2v", **{**native_i2v, "prompt_upsampling": False})
    # A publication without the tower's shards is loaded as before.
    assert not include_visual(towerless, "towerless", **medium)


def test_kept_inferencer_answers_a_reasoner_medium_after_a_text_only_request(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request's load is the only one: a text-only first request must not leave a later medium without the
    tower (the original's handle had it from its load)."""
    import dataclasses

    nano = dataclasses.replace(
        multimodal.snapshot,
        transformer={**multimodal.snapshot.transformer, "model_type": "qwen3_vl_text"},
        weight_map={"visual.patch_embed.proj.weight": "vision_encoder/model.safetensors"},
    )
    multimodal.snapshot = nano
    loads: list[dict[str, Any]] = []
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: nano)
    monkeypatch.setattr(
        loading_pipeline, "load_mot_inference", lambda source, **kwargs: loads.append(kwargs) or multimodal
    )
    Image.new("RGB", (64, 64)).save(tmp_path / "frame.png")
    kept = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    (text,) = kept.run([_request(tmp_path, model_mode="reasoner", prompt="Describe.")], tmp_path / "text")
    (medium,) = kept.run(
        [_request(tmp_path, model_mode="reasoner", prompt="Describe.", vision_path="frame.png")], tmp_path / "medium"
    )
    assert text.status == "success" and medium.status == "success"
    assert [load.get("include_visual") for load in loads] == [True]


def test_resident_handle_loads_the_visual_tower_once_and_answers_a_reasoner_medium(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The original built the tower with every Nano / Super load, so the handle a resident caller kept answered a
    reasoner medium. The eager load knows no request: it builds the tower the publication bundles."""
    import dataclasses

    nano = dataclasses.replace(
        multimodal.snapshot,
        transformer={**multimodal.snapshot.transformer, "model_type": "qwen3_vl_text"},
        weight_map={"visual.patch_embed.proj.weight": "vision_encoder/model.safetensors"},
    )
    multimodal.snapshot = nano
    loads: list[dict[str, Any]] = []
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: nano)
    monkeypatch.setattr(
        loading_pipeline, "load_mot_inference", lambda source, **kwargs: loads.append(kwargs) or multimodal
    )
    setup = SimpleNamespace(
        output_dir=tmp_path / "out",
        use_vae_decode_compile=False,
        use_vae_encode_compile=False,
        use_taehv_super_decoder=False,
        use_separate_pipeline_vision_decode_gpu=False,
        diffusion_cache=False,
        sample_overrides=None,
        max_model_len=None,
        max_num_seqs=1,
    )
    resident = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    resident.load_published(setup)
    assert [load.get("include_visual") for load in loads] == [True]
    pipe = OmniInference(setup_args=setup, model=multimodal, inferencer=resident)

    Image.new("RGB", (8, 6), (200, 30, 90)).save(tmp_path / "cube.png")
    sample = OmniSampleOverrides(
        name="resident",
        output_dir=tmp_path / "out" / "resident",
        model_mode=ModelMode.REASONER,
        prompt="Describe.",
        vision_path=str(tmp_path / "cube.png"),
    ).build_sample(model_config=resident.settings)
    (result,) = pipe.generate([sample])
    assert result.outputs[0].content == {"reasoner_text": "a blue cube"}
    # The handle output-indexes each sample's directory, as its batches always did.
    assert (tmp_path / "out" / "resident" / "reasoner_text.txt").read_text() == "a blue cube"
    # The request ran on the model the eager load built: one load, and the decode saw the image.
    assert len(loads) == 1 and multimodal.calls == []
    (call,) = multimodal.net.calls
    assert call["input_ids"].tolist() == [[1, 11, 20, *_text_ids("Describe.")]]
    assert call["pixel_values"].shape == (1, 6, 8, 3) and call["image_grid_thw"].tolist() == [[1, 6, 8]]


def test_run_forwards_resolved_degrees_to_the_loader(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    monkeypatch.setattr(
        inferencer, "_init_distributed", lambda: pytest.fail("an initialized group is adopted, not re-created")
    )
    recorded: dict[str, Any] = {}

    def load_mot_inference(source: Path, **kwargs: Any) -> RecordingPipeline:
        recorded.update(source=source, **kwargs)
        return pipeline

    monkeypatch.setattr(loading_pipeline, "load_mot_inference", load_mot_inference)
    # A real one-rank group stands in for torchrun's: the runner adopts it and leaves it initialized.
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'gloo-init'}", rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
        results = standalone.run([_request(tmp_path, seed=4)], tmp_path / "out")
        assert dist.is_initialized()
    finally:
        dist.destroy_process_group()
    assert results[0].status == "success" and standalone.executor is pipeline
    assert recorded == {
        "source": tmp_path,
        "device": "cpu",
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "dp_shard_size": 1,
        "cp_size": 1,
        "cfgp_size": 2,
        "ep_size": 1,
        # RF-033-1: the route's translated compile switches at their original Omni defaults.
        "compile_config": CompileConfig(
            enabled=True, use_cuda_graphs=False, cuda_graph_scope="block", compiled_region="all", compile_dynamic=True
        ),
    }
    assert _receipt(tmp_path / "out" / "sample")["status"] == "success"


def test_component_loader_forwards_degrees_to_load_mot_network(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import AutoTokenizer

    from cosmos_framework.inference.codecs.wan import WanVideoCodec
    from cosmos_framework.inference.config import hf as hf_config

    recorded: dict[str, Any] = {}
    network = torch.nn.Linear(1, 1)

    def load_mot_network(snapshot: DiffusersSnapshot, **kwargs: Any) -> torch.nn.Module:
        recorded.update(snapshot=snapshot, **kwargs)
        return network

    monkeypatch.setattr(loading_pipeline, "load_mot_network", load_mot_network)
    monkeypatch.setattr(WanVideoCodec, "from_pretrained", lambda *args, **kwargs: "codec")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: "tokenizer")
    config = SimpleNamespace(parallelism=ParallelismConfig())
    components = loading_pipeline._load_components(
        pipeline.snapshot, config, device="cpu", dp_shard_size=2, cp_size=2, cfgp_size=1
    )
    assert recorded == {
        "snapshot": pipeline.snapshot,
        "device": "cpu",
        "pipeline_config": config,
        "dp_shard_size": 2,
        "cp_size": 2,
        "cfgp_size": 1,
        "ep_size": 1,
        "moe_backend": None,  # unset: load_mot_network keeps each expert's configured backend
    }
    assert (components.network, components.video_tokenizer, components.text_tokenizer, components.snapshot) == (
        network,
        "codec",
        "tokenizer",
        pipeline.snapshot,
    )
    # The public loader threads the degrees into the component loader it hands to the executor builder.
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    monkeypatch.setattr(hf_config, "pipeline_config_from_hf", lambda *args, **kwargs: config)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        loading_pipeline,
        "build_mot_executor_from_hf",
        lambda snapshot, **kwargs: captured.update(snapshot=snapshot, **kwargs) or "executor",
    )
    assert loading_pipeline.load_mot_inference(tmp_path, device="cpu", dp_shard_size=2, cp_size=2, cfgp_size=1) == (
        "executor"
    )
    loader_partial = captured["component_loader"]
    assert loader_partial.func is loading_pipeline._load_components and loader_partial.args == (pipeline.snapshot,)
    assert loader_partial.keywords == {"device": "cpu", "dp_shard_size": 2, "cp_size": 2, "cfgp_size": 1, "ep_size": 1}
    assert captured["config"] is config and captured["snapshot"] is pipeline.snapshot


_TWO_RANK_CALL_KEYS = ("prompts", "seed", "height", "width", "num_frames", "fps", "num_steps", "guidance", "shift")
_RANK0_T2I_TREE = [
    "inference_config.json",
    "sample/sample_args.json",
    "sample/sample_outputs.json",
    "sample/vision.jpg",
    "setup_args.json",
]
# A two-output sample keeps the per-output index directories.
_RANK0_T2I_TREE_TWO_OUTPUTS = [
    "inference_config.json",
    "sample/0/sample_args.json",
    "sample/0/sample_outputs.json",
    "sample/0/vision.jpg",
    "setup_args.json",
]


def _fail_text_writes_of(filename: str) -> None:
    """Make every ``Path.write_text`` of ``filename`` in this process fail as an unwritable location would."""
    write_text = Path.write_text

    def write_text_unless_named(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self.name in {filename, f"{filename}.tmp"}:
            raise PermissionError(13, "Permission denied", str(self))
        return write_text(self, data, *args, **kwargs)

    Path.write_text = write_text_unless_named  # type: ignore[method-assign]


class _ExecutorWithMesh(_ExecutorWithPipeline):
    """A supplied executor whose pipeline carries a real mesh: ``pipeline.parallel_dims`` (dp_shard, cp, cfgp)."""

    def __init__(self, pipeline: RecordingPipeline, *, cp_size: int, cfgp_size: int, dp_shard: int = 1) -> None:
        super().__init__(pipeline)
        pipeline.parallel_dims = SimpleNamespace(dp_shard=dp_shard, cp_size=cp_size, cfgp_size=cfgp_size)

    def generate(self, prompts: list[str], **kwargs: Any) -> list[torch.Tensor]:
        return self.pipeline.generate(prompts, **kwargs)


class _BatchPipeline(RecordingPipeline):
    """RecordingPipeline over per-sample geometry lists (RF-031-b); records the latent-only calls as well."""

    def __init__(self, snapshot: DiffusersSnapshot) -> None:
        super().__init__(snapshot)
        self.latent_calls: list[dict[str, Any]] = []

    @staticmethod
    def _geometry(kwargs: dict[str, Any], count: int) -> list[tuple[int, int, int]]:
        # A scalar keyword describes every sample of the batch, a list one sample each.
        per_sample = [
            list(kwargs[name]) if isinstance(kwargs[name], list) else [kwargs[name]] * count
            for name in ("num_frames", "height", "width")
        ]
        return list(zip(*per_sample))

    def generate(self, captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
        self.calls.append({"prompts": captions, **kwargs})
        return [torch.zeros(1, 3, t, h, w, dtype=self.dtype) for t, h, w in self._geometry(kwargs, len(captions))]

    def generate_latents(self, captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
        self.latent_calls.append({"prompts": captions, **kwargs})
        return [torch.zeros(1, 16, 1, h // 16, w // 16) for _, h, w in self._geometry(kwargs, len(captions))]


_BATCH_CALL_KEYS = (*_TWO_RANK_CALL_KEYS, "use_batched_cfg", "negative_prompts", "system_prompt")


def _two_rank_runner_worker(rank: int, directory: str, scenario: dict[str, Any]) -> None:
    """Run the standalone runner on one of two gloo ranks; a failure is injected after a completed collective."""
    root = Path(directory)
    # ``world_size`` (default 2) sizes the gloo group; a node that needs more ranks says so.
    world_size = int(scenario.get("world_size", 2))
    if scenario.get("torchrun_env", True):
        # The runner reads the torchrun environment at call time; it is set here, inside the child.
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank))
    else:
        # A caller-created group without the torchrun environment (the API path).
        for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            os.environ.pop(name, None)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'gloo-init'}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=15),
    )
    report: dict[str, Any] = {"rank": rank, "env": {name: os.environ.get(name) for name in ("RANK", "WORLD_SIZE")}}
    try:
        fake = _BatchPipeline(_snapshot(root))
        supplied: Any = fake
        report["warnings"] = []
        warning = inferencer.log.warning

        def record_warning(message: str, *args: Any, **kwargs: Any) -> None:
            report["warnings"].append(message)
            warning(message, *args, **kwargs)

        inferencer.log.warning = record_warning
        if scenario.get("cold_load"):
            # The loader path: the snapshot lookup and the loader are stood in for, and every loader
            # call is counted so a test can assert that no rank started loading.
            supplied = None
            inferencer.DiffusersSnapshot.from_pretrained = staticmethod(lambda *args, **kwargs: fake.snapshot)
            report["load_calls"] = 0

            def load_mot_inference(source: Path, **kwargs: Any) -> RecordingPipeline:
                report["load_calls"] += 1
                return fake

            loading_pipeline.load_mot_inference = load_mot_inference
        if scenario.get("current_device") is not None:
            # The caller bound each rank to its own GPU (torch.cuda.set_device); no device exists here.
            bound = scenario["current_device"][rank]
            torch.cuda.current_device = lambda: bound
        if scenario.get("parallel_dims") is not None:
            # A supplied executor whose pipeline carries a real mesh (cp, cfgp) on this two-rank group.
            cp_size, cfgp_size = scenario["parallel_dims"]
            supplied = _ExecutorWithMesh(fake, cp_size=cp_size, cfgp_size=cfgp_size)
        generate = fake.generate
        generate_latents = fake.generate_latents
        failing_rank = scenario.get("failing_rank")
        # RF-031-b: ``fail_batch`` = (rank, batch index) fails that rank's generation of that batch.
        fail_batch = scenario.get("fail_batch")
        # One failure kind (``failure``) or several at once (``failures``: a writer-side guardrail block
        # beside a peer's runtime error exercises the original's mixed-failure decision).
        failures = set(scenario.get("failures", ()))
        if scenario.get("failure"):
            failures.add(scenario["failure"])
        if rank == 0 and scenario.get("writer_write_fails"):
            _fail_text_writes_of(scenario["writer_write_fails"])
        resolve = inferencer._resolve_parallelism

        def record_resolution(**kwargs: Any) -> tuple[int, int, int]:
            resolved = resolve(**kwargs)
            report["resolution"] = {"world_size": kwargs.get("world_size"), "degrees": list(resolved)}
            return resolved

        inferencer._resolve_parallelism = record_resolution
        if scenario.get("build_error"):
            # The named request passes validation and fails while its sample is built, on every rank.
            build_sample = inferencer._build_sample

            def build_or_fail(request: OmniSampleOverrides, settings: Any) -> Any:
                if request.name == scenario["build_error"]:
                    raise ValueError("stand-in build failure")
                return build_sample(request, settings)

            inferencer._build_sample = build_or_fail

        def generate_then_maybe_fail(captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
            outputs = generate(captions, **kwargs)
            # Decode may fail on one rank after all forward collectives finish; this does
            # not simulate a failure inside a collective.
            completed_forward = torch.tensor(1)
            dist.all_reduce(completed_forward)
            assert completed_forward.item() == world_size
            if "runtime" in failures and len(fake.calls) == 1 and failing_rank in (rank, -2):
                raise RuntimeError(f"decode failed on rank {rank}")
            if fail_batch is not None and rank == fail_batch[0] and len(fake.calls) == fail_batch[1] + 1:
                raise RuntimeError(f"decode failed on rank {rank} in batch {fail_batch[1]}")
            return outputs

        def generate_latents_then_vote(captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
            # The latent-only call of the loaded path issues the same per-batch collective as the
            # generate stand-in, so a replica's ranks stay aligned whichever entry each rank takes.
            outputs = generate_latents(captions, **kwargs)
            completed_forward = torch.tensor(1)
            dist.all_reduce(completed_forward)
            assert completed_forward.item() == world_size
            return outputs

        fake.generate = generate_then_maybe_fail
        fake.generate_latents = generate_latents_then_vote
        guardrails = bool(failures & {"text_guardrail", "video_guardrail"})
        if guardrails:
            FakeGuardrails(
                pytest.MonkeyPatch(),
                blocked_text="red" if "text_guardrail" in failures else None,
                block_video="video_guardrail" in failures,
            )
        if scenario.get("guardrail_create_fails") is not None:
            # One rank cannot build its guardrail runners (missing weights, out of memory); the other builds
            # the scripted ones.
            guardrails = True
            if rank == scenario["guardrail_create_fails"]:

                def create_or_fail(**options: bool) -> inferencer.GuardrailRunners:
                    raise RuntimeError(f"guardrail construction failed on rank {rank}")

                inferencer.GuardrailRunners.create = create_or_fail  # type: ignore[method-assign]
            else:
                FakeGuardrails(pytest.MonkeyPatch())
        out_dir = root / "out" if scenario.get("shared_output") else root / f"out-{rank}"
        try:
            results = runner.run_inference(
                [root / name for name in scenario.get("requests") or [scenario["request"]]],
                out_dir,
                pipeline=supplied,
                device=scenario.get("device", "cpu"),
                local_files_only=True,
                keep_going=scenario.get("keep_going", False),
                skip_invalid_samples=scenario.get("skip_invalid_samples", False),
                guardrails=guardrails,
                parallelism_preset=scenario.get("parallelism_preset", "latency"),
                dp_shard_size=scenario.get("dp_shard_size", 0),
                cp_size=scenario.get("cp_size", 0),
                cfgp_size=scenario.get("cfgp_size", 0),
                max_model_len=scenario.get("max_model_len"),
                max_num_seqs=scenario.get("max_num_seqs", 1),
                use_batched_cfg=scenario.get("use_batched_cfg", False),
            )
            report["results"] = [[result.name, result.status, result.message] for result in results]
        except Exception as error:
            chain: list[BaseException] = []
            cursor: BaseException | None = error
            while cursor is not None and cursor not in chain:
                chain.append(cursor)
                cursor = cursor.__cause__
            # The run aborts with the original's wrapper (a ValueError naming the sample, chained from the error);
            # a guardrail block keeps its stage and sample identity on the chained GuardrailBlockedError.
            guardrail = next((e for e in chain if isinstance(e, inferencer.GuardrailBlockedError)), None)
            report["error"] = {
                "type": type(error).__name__,
                "message": str(error),
                "stage": None if guardrail is None else guardrail.stage,
                "sample_name": None if guardrail is None else guardrail.sample_name,
            }
            report["cause"] = None if error.__cause__ is None else type(error.__cause__).__name__
            report["cause_chain"] = [type(e).__name__ for e in chain[1:]]
        report["calls"] = [{key: call.get(key) for key in _TWO_RANK_CALL_KEYS} for call in fake.calls]
        report["batch_calls"] = [{key: call.get(key) for key in _BATCH_CALL_KEYS} for call in fake.calls]
        report["latent_calls"] = [{key: call.get(key) for key in _BATCH_CALL_KEYS} for call in fake.latent_calls]
        report["reasoner_seeds"] = [call.get("seed") for call in fake.net.calls]
        report["reasoner_limits"] = [call.get("max_new_tokens") for call in fake.net.calls]
        report["files"] = (
            sorted(str(path.relative_to(out_dir)) for path in out_dir.rglob("*") if path.is_file())
            if out_dir.exists()
            else []
        )
        report["initialized"] = dist.is_initialized()
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


def _run_two_ranks(tmp_path: Path, scenario: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """One report per rank, rank order; ``scenario["world_size"]`` (default 2) ranks are spawned."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    world_size = int(scenario.get("world_size", 2))
    context = mp.spawn(_two_rank_runner_worker, args=(str(tmp_path), scenario), nprocs=world_size, join=False)
    try:
        # Measured 22-29 s per node on a shared aarch64 login node (two children importing the
        # inference stack); the deadline leaves room for a 4x slower CI runner under timeout(240),
        # and grows with the number of children.
        deadline = time.monotonic() + 90 * world_size
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"The {world_size}-rank standalone run did not complete within {90 * world_size} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    reports = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(world_size)]
    assert [report["rank"] for report in reports] == list(range(world_size))
    return tuple(reports)


# Two spawned children re-import this module (torch and the inference stack); budget like the other
# subprocess tests (22-29 s measured locally, see _run_two_ranks).
@pytest.mark.timeout(240)
@pytest.mark.parametrize("shared_output", [False, True], ids=["per-rank-output", "shared-output"])
def test_two_rank_run_writes_only_on_the_replica_writer(tmp_path: Path, shared_output: bool) -> None:
    _request(tmp_path, seed=4)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "shared_output": shared_output})
    assert "error" not in rank0 and "error" not in rank1
    # With the latency preset two ranks form one replica (cfgp=2, cp=1): both generate the same
    # sample with the same arguments; only the replica's first rank writes.
    assert rank0["calls"] == rank1["calls"] and len(rank0["calls"]) == 1
    assert rank0["calls"][0]["seed"] == [4]
    assert rank0["calls"][0]["prompts"] == [
        (
            "A red cube. This image is of 256x256 resolution."
            if _PUBLIC_INFERENCE_CAPTIONS
            else "A red cube.\n\nMeta: This image is of 256x256 resolution."
        )
    ]
    assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
    assert rank0["files"] == _RANK0_T2I_TREE
    assert rank1["files"] == (_RANK0_T2I_TREE if shared_output else [])
    # The group was adopted, not destroyed, by the run.
    assert rank0["initialized"] and rank1["initialized"]
    out_dir = tmp_path / ("out" if shared_output else "out-0")
    receipt = _receipt(out_dir / "sample")
    assert receipt["status"] == "success" and receipt["args"]["seed"] == 4
    with Image.open(out_dir / "sample" / "vision.jpg") as picture:
        assert picture.size == (256, 256)


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "failing_rank,failure,keep_going",
    [
        (1, "runtime", False),
        (0, "runtime", False),
        (-2, "runtime", False),
        (0, "text_guardrail", False),
        (1, "runtime", True),
        (0, "text_guardrail", True),
    ],
    ids=[
        "runtime-rank1",
        "runtime-rank0",
        "runtime-both",
        "text-guardrail-rank0",
        "runtime-rank1-keep-going",
        "text-guardrail-rank0-keep-going",
    ],
)
# Budget only (RF-032-4 VTC-279): 26.0 s in the shadow CI's [b4] lane order on the x86 pod (junit of job 532688360
# (pipeline 79844258, lane [b4])), 12.5 s in the same lane order on an ARM cpu node; within 2.5x of the lanes' 60 s
# pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
def test_two_rank_failure_protocol(tmp_path: Path, failing_rank: int, failure: str, keep_going: bool) -> None:
    if keep_going and failure == "text_guardrail":
        # The scripted guardrail blocks "red"; a second, passing request shows the run continues.
        request = _requests(
            tmp_path,
            {"name": "red", "prompt": "A red cube.", "num_frames": 1, "seed": 4},
            {"name": "blue", "prompt": "A blue cube.", "num_frames": 1, "seed": 5},
        )
    else:
        request = _request(tmp_path, seed=4, num_outputs=2 if keep_going else 1)
    scenario = {"request": request.name, "failing_rank": failing_rank, "failure": failure, "keep_going": keep_going}
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    # keep_going runs a two-output sample (index directories); the guardrail keep_going case and the abort cases
    # run single-output samples, which write directly under their name.
    sample_dir = tmp_path / "out-0" / ("red" if failure == "text_guardrail" and keep_going else "sample")
    name = sample_dir.name
    first = sample_dir / "0" if keep_going and failure != "text_guardrail" else sample_dir
    peer_message = "A different GPU rank failed."
    if failure == "runtime":
        expected = {
            0: "decode failed on rank 0" if failing_rank in (0, -2) else peer_message,
            1: "decode failed on rank 1" if failing_rank in (1, -2) else peer_message,
        }
    else:
        expected = {
            0: f"Guardrail blocked prompt '{first}'",
            1: "Guardrail blocked generation on another GPU rank.",
        }
    receipt_message = f"Error generating sample '{name}': {expected[0]}"
    if keep_going:
        # Every rank continues in lockstep; the writer records the failure and the following success.
        assert "error" not in rank0 and "error" not in rank1
        assert [call["seed"] for call in rank0["calls"]] == [[4], [5]] == [call["seed"] for call in rank1["calls"]]
        second = "blue" if failure == "text_guardrail" else "sample"
        assert rank0["results"] == [[name, "error", receipt_message], [second, "success", None]]
        assert rank1["results"] == []
        second_dir = tmp_path / "out-0" / second
        if second != "blue":
            second_dir = second_dir / "1"
        assert _receipt(second_dir)["status"] == "success"
    else:
        # Every rank aborts after the synchronized vote: failed ranks with their own error, the
        # others with the original cross-rank message (a guardrail block keeps its stage and sample).
        for rank, report in ((0, rank0), (1, rank1)):
            assert "results" not in report
            # The original's abort form: a ValueError naming the sample, chained from the rank's own error or from
            # the vote's peer error; a guardrail block keeps its stage and sample on the chained error.
            assert report["error"]["type"] == "ValueError"
            assert report["error"]["message"] == f"Error generating sample '{name}': {expected[rank]}"
            if failure == "runtime":
                assert report["cause"] == "RuntimeError"
            else:
                assert report["cause"] == "GuardrailBlockedError"
                assert (report["error"]["stage"], report["error"]["sample_name"]) == ("text_guardrail", str(first))
        assert [call["seed"] for call in rank0["calls"]] == [[4]] == [call["seed"] for call in rank1["calls"]]
    # Receipts and media exist on the writer only. When only the peer failed, the writer's own
    # generation had completed and been saved before the vote reported the failure.
    assert rank1["files"] == []
    receipt = _receipt(first)
    assert receipt["status"] == "error" and receipt["message"] == receipt_message
    assert (first / "vision.jpg").exists() == (failure == "runtime" and failing_rank == 1)
    assert (first / "sample_args.json").is_file()


@pytest.mark.timeout(240)
def test_two_rank_skip_receipts_are_written_by_the_writer_only(tmp_path: Path) -> None:
    request = _requests(
        tmp_path,
        {"name": "sound", "prompt": "A red cube.", "num_frames": 1, "enable_sound": True},
        {"name": "ok", "prompt": "A red cube.", "num_frames": 1, "seed": 4},
    )
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": request.name, "skip_invalid_samples": True})
    assert "error" not in rank0 and "error" not in rank1
    assert rank0["calls"] == rank1["calls"] and [call["seed"] for call in rank0["calls"]] == [[4]]
    assert [result[:2] for result in rank0["results"]] == [["sound", "skip"], ["ok", "success"]]
    assert rank0["results"][0][2].startswith("Skipping sample 'sound': ")
    assert rank1["results"] == []
    assert rank0["files"] == [
        "inference_config.json",
        "ok/sample_args.json",
        "ok/sample_outputs.json",
        "ok/vision.jpg",
        "setup_args.json",
        "sound/sample_outputs.json",
    ]
    assert rank1["files"] == []
    assert _receipt(tmp_path / "out-0" / "sound")["status"] == "skip"


def _artifacts(out_dir: Path) -> dict[str, bytes]:
    """Every file under ``out_dir``, with the directory's own path normalized out of the documents."""
    return {
        str(path.relative_to(out_dir)): path.read_bytes().replace(str(out_dir).encode(), b"<out>")
        for path in sorted(out_dir.rglob("*"))
        if path.is_file()
    }


def _t2i_cli_scenario(tmp_path: Path, out_dir: Path) -> dict[str, bytes]:
    """The scenario of ``test_t2i_cli_preserves_defaults_overrides_metadata_and_pixels`` on a fresh pipeline."""
    pipeline = RecordingPipeline(_snapshot(tmp_path))
    request = _request(tmp_path, seed=4, num_outputs=2)
    options = tyro.cli(runner.InferenceArgs, args=["-i", str(request), "-o", str(out_dir), "--seed", "9"])
    results = runner.run_inference(options.input, options.output, sample_overrides=options.sample, pipeline=pipeline)
    assert [call["seed"] for call in pipeline.calls] == [[9], [10]]
    assert all(call["num_steps"] == 50 and call["guidance"] == 4.0 and call["shift"] == 3 for call in pipeline.calls)
    assert pipeline.calls[0]["prompts"] == [
        (
            "A red cube. This image is of 256x256 resolution."
            if _PUBLIC_INFERENCE_CAPTIONS
            else "A red cube.\n\nMeta: This image is of 256x256 resolution."
        )
    ]
    for index, result in enumerate(results):
        assert result.status == "success"
        directory = out_dir / "sample" / str(index)
        assert result.outputs[0].files == [directory / "vision.jpg"]
        saved = json.loads((directory / "sample_outputs.json").read_text())
        assert saved["args"]["seed"] == 9 + index
        with Image.open(directory / "vision.jpg") as picture:
            assert picture.size == (256, 256)
            assert np.asarray(picture).min() == np.asarray(picture).max() == 127
    return _artifacts(out_dir)


def _setup_args_scenario(tmp_path: Path, out_dir: Path) -> dict[str, bytes]:
    """The scenario of ``test_setup_args_document_records_the_resolved_runner_options`` on a fresh pipeline."""
    pipeline = RecordingPipeline(_snapshot(tmp_path))
    request = _request(tmp_path, seed=4)
    results = runner.run_inference(
        [request],
        out_dir,
        checkpoint_path="nvidia/Cosmos3-Nano",
        revision="main",
        device="cpu",
        local_files_only=True,
        sample_overrides=OmniSampleOverrides(seed=9),
        pipeline=pipeline,
        keep_going=True,
    )
    assert results[0].status == "success" and pipeline.calls[0]["seed"] == [9]
    text = (out_dir / "setup_args.json").read_text()
    document = json.loads(text)
    # Receiving review restores the complete legacy setup on this path too.
    resolved = OmniSetupArgs.model_validate_json(text)
    assert document == resolved.model_dump(mode="json")
    assert text == resolved.model_dump_json(indent=2)
    assert resolved.checkpoint_path == "nvidia/Cosmos3-Nano"
    assert resolved.config_file == "cosmos_framework/configs/base/config.py"
    assert resolved.output_dir == out_dir
    assert resolved.experiment == "" and resolved.experiment_overrides == []
    assert resolved.keep_going is True and resolved.skip_invalid_samples is False
    assert resolved.guardrails is False and resolved.offload_guardrail_models is False
    assert resolved.sample_overrides == OmniSampleOverrides(seed=9)
    assert (resolved.dp_shard_size, resolved.dp_replicate_size, resolved.cp_size, resolved.cfgp_size) == (1, 1, 1, 1)
    assert resolved.sampler == "unipc" and resolved.use_torch_compile is True
    assert resolved.use_cuda_graphs is False and resolved.compiled_region == "all" and resolved.compile_dynamic is True
    assert (out_dir / "inference_config.json").is_file()
    return _artifacts(out_dir)


@pytest.mark.parametrize("scenario", [_t2i_cli_scenario, _setup_args_scenario], ids=["t2i-cli", "setup-args"])
def test_single_process_paths_are_unchanged_under_world_size_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: Callable[[Path, Path], dict[str, bytes]]
) -> None:
    assert not dist.is_initialized()
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    unset = scenario(tmp_path, tmp_path / "unset")
    monkeypatch.setenv("WORLD_SIZE", "1")
    one = scenario(tmp_path, tmp_path / "one")
    # The same artifacts, byte for byte, whether WORLD_SIZE is unset or 1; no process group was created.
    assert unset == one
    assert {"setup_args.json", "inference_config.json"} <= set(one)
    assert {"sample/0/sample_args.json", "sample/0/vision.jpg"} <= set(one) or {
        "sample/sample_args.json",
        "sample/vision.jpg",
    } <= set(one)
    assert not dist.is_initialized()


_PARALLELISM_OPTIONS = ("parallelism_preset", "dp_shard_size", "cp_size", "cfgp_size")


def test_cli_parses_parallelism_flags_and_forwards_them(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    assert [getattr(defaults, name) for name in _PARALLELISM_OPTIONS] == ["latency", 0, 0, 0]
    flags = ["--parallelism-preset", "throughput", "--dp-shard-size", "2", "--cp-size", "2", "--cfgp-size", "1"]
    options = tyro.cli(runner.InferenceArgs, args=[*argv, *flags])
    assert [getattr(options, name) for name in _PARALLELISM_OPTIONS] == ["throughput", 2, 2, 1]
    with pytest.raises(SystemExit):
        tyro.cli(runner.InferenceArgs, args=[*argv, "--parallelism-preset", "fast"], console_outputs=False)
    # The CLI adds no second validation: an out-of-range degree is accepted by tyro and rejected by run()
    # with the original schema's message, before anything is written.
    assert tyro.cli(runner.InferenceArgs, args=[*argv, "--cfgp-size", "3"]).cfgp_size == 3
    with pytest.raises(ValueError, match="cfgp_size"):
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline, cfgp_size=3)
    assert pipeline.calls == [] and not (tmp_path / "out").exists()

    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda input_paths, output_dir, **kwargs: recorded.update(kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, *flags])
    runner.main()
    assert {name: recorded[name] for name in _PARALLELISM_OPTIONS} == {
        "parallelism_preset": "throughput",
        "dp_shard_size": 2,
        "cp_size": 2,
        "cfgp_size": 1,
    }


def test_cli_parses_the_attention_io_layout_and_the_published_loader_receives_it(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # legacy: ``--attention-io-layout`` (common/args.py ParallelismOverrides) reaches the published model's config
    # (model.py from_pretrained_dcp); the route had the setup field and no way to set it.
    request = _request(tmp_path, seed=4)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    assert tyro.cli(runner.InferenceArgs, args=argv).attention_io_layout == "sequence_sharded"
    flags = ["--attention-io-layout", "replicated"]
    assert tyro.cli(runner.InferenceArgs, args=[*argv, *flags]).attention_io_layout == "replicated"
    with pytest.raises(SystemExit):
        tyro.cli(runner.InferenceArgs, args=[*argv, "--attention-io-layout", "head_sharded"], console_outputs=False)
    recorded: dict[str, Any] = {}
    with monkeypatch.context() as patch:
        patch.setattr(runner, "run_inference", lambda input_paths, output_dir, **kwargs: recorded.update(kwargs) or [])
        patch.setattr(sys, "argv", ["inference", *argv, *flags])
        runner.main()
    assert recorded["attention_io_layout"] == "replicated"

    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    loads: list[dict[str, Any]] = []
    monkeypatch.setattr(
        loading_pipeline, "load_mot_inference", lambda source, **kwargs: loads.append(kwargs) or pipeline
    )
    published = {"checkpoint_path": str(tmp_path), "device": "cpu", "local_files_only": True}
    (result,) = runner.run_inference([request], tmp_path / "replicated", attention_io_layout="replicated", **published)
    assert result.status == "success" and loads[-1]["attention_io_layout"] == "replicated"
    assert json.loads((tmp_path / "replicated" / "setup_args.json").read_text())["attention_io_layout"] == "replicated"
    # The default layout is the loader's own default: the loader call is the one it was.
    (result,) = runner.run_inference([request], tmp_path / "default", **published)
    assert result.status == "success" and len(loads) == 2 and "attention_io_layout" not in loads[-1]
    assert (
        json.loads((tmp_path / "default" / "setup_args.json").read_text())["attention_io_layout"] == "sequence_sharded"
    )


def test_sync_distributed_errors_single_process_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not dist.is_initialized()
    monkeypatch.setattr(
        torch, "zeros", lambda *args, **kwargs: pytest.fail("no error flag tensor without a process group")
    )
    error = RuntimeError("decode failed")
    with pytest.raises(RuntimeError) as raised:
        with inferencer.sync_distributed_errors(torch.device("cpu")):
            raise error
    # The same exception instance propagates; a successful body runs exactly once.
    assert raised.value is error
    entered = 0
    with inferencer.sync_distributed_errors(torch.device("cpu")):
        entered += 1
    assert entered == 1


# ---- RF-031-a step 1 review follow-ups: writer-only writes inside votes; adopted group without torchrun env ----


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "document",
    ["setup_args.json", "inference_config.json", "sample_outputs.json"],
    ids=["setup-args", "inference-config", "error-receipt"],
)
# Budget only (RF-032-4 VTC-275): 27.9 s in the shadow CI's [b4] lane order on the x86 pod (junit of job 532688360
# (pipeline 79844258, lane [b4])), 12.3 s in the same lane order on an ARM cpu node; within 2.5x of the lanes' 60 s
# pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
def test_two_rank_writer_document_failures_abort_every_rank(tmp_path: Path, document: str) -> None:
    _request(tmp_path, seed=4, num_outputs=2)
    scenario: dict[str, Any] = {"request": "sample.json", "writer_write_fails": document, "keep_going": True}
    if document == "sample_outputs.json":
        # Rank 0's first generation fails; the error receipt that records it cannot be written.
        scenario.update(failing_rank=0, failure="runtime")
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    # The writer's documents are voted: rank 0 raises its write error and rank 1 the peer error at the
    # same vote, instead of rank 1 waiting at the next vote (the second sample under keep_going) for a
    # writer that already left. Neither rank generates past the failed document.
    assert "results" not in rank0 and "results" not in rank1
    assert rank0["error"]["type"] == "PermissionError"
    assert (
        rank0["error"]["message"] == f"[Errno 13] Permission denied: '{tmp_path / 'out-0'}{_document_path(document)}'"
    )
    assert rank1["error"] == {
        "type": "RuntimeError",
        "message": "A different GPU rank failed.",
        "stage": None,
        "sample_name": None,
    }
    seeds = [[4]] if document == "sample_outputs.json" else []
    assert [call["seed"] for call in rank0["calls"]] == seeds == [call["seed"] for call in rank1["calls"]]
    written_before = {
        "setup_args.json": [],
        "inference_config.json": ["setup_args.json"],
        "sample_outputs.json": ["inference_config.json", "sample/0/sample_args.json", "setup_args.json"],
    }
    assert rank0["files"] == written_before[document] and rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


def _document_path(document: str) -> str:
    return f"/{document}" if document != "sample_outputs.json" else f"/sample/0/{document}.tmp"


@pytest.mark.timeout(240)
def test_two_rank_adopted_group_without_torchrun_env_is_rank_aware(tmp_path: Path) -> None:
    _request(tmp_path, seed=4)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "torchrun_env": False})
    assert "error" not in rank0 and "error" not in rank1
    # Without RANK/WORLD_SIZE the caller's group names the world: the latency preset resolves cfgp=2,
    # cp=1 for the two ranks and only rank 0 writes (from the environment alone every rank is rank 0 of 1).
    assert rank0["env"] == rank1["env"] == {"RANK": None, "WORLD_SIZE": None}
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 1, 2]}
    assert rank0["calls"] == rank1["calls"] and len(rank0["calls"]) == 1 and rank0["calls"][0]["seed"] == [4]
    assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
    assert rank0["files"] == _RANK0_T2I_TREE and rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


# ---- REVIEW-15069 interim follow-ups: real-mesh replica gate, adopted-group device, voted build pass,
# the original's guardrail decision paths, two-rank reasoner ----


_RANK1_T2I_TREE = ["sample/1/sample_args.json", "sample/1/sample_outputs.json", "sample/1/vision.jpg"]


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "cp_size,cfgp_size",
    [(1, 1), (1, 2), (2, 1), (2, 2)],
    ids=["cp1-cfgp1-accepted-two-replicas", "cp1-cfgp2-accepted", "cp2-cfgp1-accepted", "cp2-cfgp2-rejected"],
)
# Budget only (RF-032-4 VTC-277): 26.6 s over 2 parameters in the shadow CI's [b4] lane order on the x86 pod (junit of
# job 532688360 (pipeline 79844258, lane [b4])), 12.5 s in the same lane order on an ARM cpu node; within 2.5x of the
# lanes' 60 s pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
def test_two_rank_supplied_executor_mesh_must_tile_the_world(tmp_path: Path, cp_size: int, cfgp_size: int) -> None:
    replica_size = cp_size * cfgp_size
    # Two outputs: under two replicas (RF-031-b) each rank writes one of them.
    _request(tmp_path, seed=4, num_outputs=2 if replica_size == 1 else 1)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "parallel_dims": [cp_size, cfgp_size]})
    # The resolved degrees pass the original validation on two ranks (latency preset: cp 1, cfgp 2); the
    # supplied executor's real mesh must tile the world with complete replicas (RF-031-b replaced the step-1
    # single-replica rule by ``WORLD_SIZE % (cp * cfgp) == 0``), judged with its own numbers.
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 1, 2]}
    if 2 % replica_size:
        message = f"cp_size({cp_size}) * cfgp_size({cfgp_size}) of the supplied executor must divide WORLD_SIZE(2)"
        for report in (rank0, rank1):
            # Rejected on every rank before the output directory exists: nothing generated, nothing written.
            assert "results" not in report
            assert (report["error"]["type"], report["error"]["message"]) == ("ValueError", message)
            assert report["calls"] == [] and report["files"] == []
    elif replica_size == 1:
        # Two replicas of one rank each: both ranks are writers of disjoint samples (output 0 on rank 0,
        # output 1 on rank 1), each generated once, each written under its own rank's output directory.
        assert "error" not in rank0 and "error" not in rank1
        assert [call["seed"] for call in rank0["calls"]] == [[4]] and [call["seed"] for call in rank1["calls"]] == [[5]]
        assert rank0["results"] == [["sample", "success", None]] == rank1["results"]
        assert rank0["files"] == _RANK0_T2I_TREE_TWO_OUTPUTS and rank1["files"] == _RANK1_T2I_TREE
        assert _receipt(tmp_path / "out-1" / "sample" / "1")["args"]["seed"] == 5
    else:
        assert "error" not in rank0 and "error" not in rank1
        assert rank0["calls"] == rank1["calls"] and len(rank0["calls"]) == 1 and rank0["calls"][0]["seed"] == [4]
        assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
        assert rank0["files"] == _RANK0_T2I_TREE and rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


def test_indexed_device_with_an_adopted_group_must_be_the_current_device(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(
        inferencer, "_init_distributed", lambda: pytest.fail("an initialized group is adopted, not re-created")
    )
    # The caller bound this rank to cuda:1 (torch.cuda.set_device); no device exists here.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'gloo-init'}", rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        with pytest.raises(
            ValueError,
            match=re.escape(
                "With an existing process group each rank runs on its current device (cuda:1); "
                "--device cuda:0 names another GPU. Pass --device cuda or cuda:1."
            ),
        ):
            runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, device="cuda:0")
        assert pipeline.calls == [] and not (tmp_path / "out").exists()

        # The rank's current device passes the check: the run proceeds to parallelism resolution.
        def resolution_reached(**kwargs: Any) -> tuple[int, int, int]:
            raise RuntimeError("resolution reached")

        monkeypatch.setattr(inferencer, "_resolve_parallelism", resolution_reached)
        with pytest.raises(RuntimeError, match="resolution reached"):
            runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, device="cuda:1")
        assert dist.is_initialized()
    finally:
        dist.destroy_process_group()
    assert pipeline.calls == [] and not (tmp_path / "out").exists()


@pytest.mark.timeout(240)
def test_two_rank_skip_receipt_write_failure_at_build_aborts_every_rank(tmp_path: Path) -> None:
    request = _requests(
        tmp_path,
        {"name": "bad", "prompt": "A red cube.", "num_frames": 1, "seed": 4},
        {"name": "ok", "prompt": "A red cube.", "num_frames": 1, "seed": 5},
    )
    scenario = {
        "request": request.name,
        "skip_invalid_samples": True,
        "build_error": "bad",
        "writer_write_fails": "sample_outputs.json",
    }
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    # The build pass runs after the barrier on every rank; its writer-only skip receipt is voted like the
    # other writer documents (D11): rank 0 raises its write error and rank 1 the peer error at that vote,
    # instead of rank 1 building, loading and waiting at the configuration-document vote for a writer
    # that already left. Nothing is generated.
    assert "results" not in rank0 and "results" not in rank1
    assert rank0["error"]["type"] == "PermissionError"
    assert rank0["error"]["message"] == (
        f"[Errno 13] Permission denied: '{tmp_path / 'out-0' / 'bad' / 'sample_outputs.json.tmp'}'"
    )
    assert rank1["error"] == {
        "type": "RuntimeError",
        "message": "A different GPU rank failed.",
        "stage": None,
        "sample_name": None,
    }
    assert rank0["calls"] == [] == rank1["calls"]
    assert rank0["files"] == ["setup_args.json"] and rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "failures",
    [("runtime", "text_guardrail"), ("video_guardrail",)],
    ids=["mixed-runtime-rank1-text-guardrail-rank0", "video-guardrail-rank0"],
)
def test_two_rank_guardrail_decisions_follow_the_original_protocol(tmp_path: Path, failures: tuple[str, ...]) -> None:
    _request(tmp_path, seed=4)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "failures": list(failures), "failing_rank": 1})
    first = tmp_path / "out-0" / "sample"
    peer = "Guardrail blocked generation on another GPU rank."
    if "runtime" in failures:
        # Rank 1's decode fails while the writer's caption is blocked in the same vote: the technical
        # failure takes precedence; the writer's error is chained from its own rejection, the failing
        # peer raises its actual error (the original's "inconsistent failures" decision).
        expected = {
            0: (
                "ValueError",
                "Error generating sample 'sample': Generation had inconsistent failures across GPU ranks.",
                "text_guardrail",
                str(first),
                "RuntimeError",
            ),
            1: ("ValueError", "Error generating sample 'sample': decode failed on rank 1", None, None, "RuntimeError"),
        }
    else:
        # The writer's decoded frames are blocked: the peer raises the original cross-rank message with
        # the video stage and the sample identity, never the reason (the runner's diagnostic names the
        # safety model, as in test_video_guardrail_block_writes_a_video_rejection_receipt).
        reason = f"Guardrail blocked video '{first}': SCRIPTEDGUARDRAIL: scripted video block"
        expected = {
            0: (
                "ValueError",
                f"Error generating sample 'sample': {reason}",
                "video_guardrail",
                str(first),
                "GuardrailBlockedError",
            ),
            1: (
                "ValueError",
                f"Error generating sample 'sample': {peer}",
                "video_guardrail",
                str(first),
                "GuardrailBlockedError",
            ),
        }
    # Every rank aborts with the original's wrapper (a ValueError naming the sample) chained from the error it caught
    # in the batch; the guardrail identity and the "inconsistent failures" decision live on the chain.
    for rank, report in ((0, rank0), (1, rank1)):
        assert "results" not in report
        kind, message, stage, sample_name, cause = expected[rank]
        assert (report["error"]["type"], report["error"]["message"]) == (kind, message)
        assert (report["error"]["stage"], report["error"]["sample_name"]) == (stage, sample_name)
        assert report["cause"] == cause
    if "runtime" in failures:
        assert rank0["cause_chain"] == ["RuntimeError", "GuardrailBlockedError"]
    assert [call["seed"] for call in rank0["calls"]] == [[4]] == [call["seed"] for call in rank1["calls"]]
    # The writer's receipt names its own error; a blocked sample is never saved; rank 1 writes nothing.
    receipt = _receipt(first)
    assert receipt["status"] == "error" and receipt["message"] == expected[0][1]  # the wrapper text is the receipt text
    assert not (first / "vision.jpg").exists() and (first / "sample_args.json").is_file()
    assert rank1["files"] == []


def _patch_vote_collectives(
    monkeypatch: pytest.MonkeyPatch, *, flag: int, gathered: list[Any], expected_group: Any = None
) -> None:
    """The original's decision-path rig (common/guardrail_outcomes_test.py:114-149 at main T f29a23915ed):
    no process group; the vote's collectives are replaced by their outcome."""
    monkeypatch.setattr(inferencer.torch, "zeros", lambda *_args, **_kwargs: torch.tensor([flag]))  # [1]
    monkeypatch.setattr(inferencer.dist, "is_initialized", lambda: True)

    def reduce(_flag: torch.Tensor, *, op: Any, group: Any = None) -> None:
        assert group is expected_group

    def world_size(group: Any = None) -> int:
        assert group is expected_group
        return 2

    def gather(
        codes: list[tuple[str, str | None] | None], _local_code: tuple[str, str | None] | None, *, group: Any = None
    ) -> None:
        assert group is expected_group
        codes[:] = gathered

    monkeypatch.setattr(inferencer.dist, "all_reduce", reduce)
    monkeypatch.setattr(inferencer.dist, "get_world_size", world_size)
    monkeypatch.setattr(inferencer.dist, "all_gather_object", gather)


@pytest.mark.parametrize("grouped", [False, True], ids=["world", "replica"])
@pytest.mark.parametrize("remote_code", ["text_guardrail", "video_guardrail", "technical_error"])
def test_distributed_rejection_is_preserved_on_a_rank_without_local_error(
    monkeypatch: pytest.MonkeyPatch, remote_code: str, grouped: bool
) -> None:
    group: Any = object() if grouped else None
    remote = (remote_code, "sample" if remote_code != "technical_error" else None)
    _patch_vote_collectives(monkeypatch, flag=1, gathered=[None, remote], expected_group=group)
    expected = RuntimeError if remote_code == "technical_error" else inferencer.GuardrailBlockedError
    with pytest.raises(expected) as error:
        with inferencer.sync_distributed_errors(torch.device("cpu"), group=group):
            pass
    if isinstance(error.value, inferencer.GuardrailBlockedError):
        assert error.value.stage == remote_code and error.value.sample_name == "sample"
        assert str(error.value) == "Guardrail blocked generation on another GPU rank."
    else:
        assert str(error.value) == "A different GPU rank failed."


def test_distributed_technical_failure_takes_precedence_over_local_block(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_vote_collectives(monkeypatch, flag=0, gathered=[("text_guardrail", "sample"), ("technical_error", None)])
    with pytest.raises(RuntimeError, match="inconsistent failures") as error:
        with inferencer.sync_distributed_errors(torch.device("cpu")):
            raise inferencer.GuardrailBlockedError("text_guardrail", "fixture")
    assert isinstance(error.value.__cause__, inferencer.GuardrailBlockedError)


# Budget only (RF-032-4 VTC-274): 28.5 s in the shadow CI's [b4] lane order on the x86 pod (junit of job 532688360
# (pipeline 79844258, lane [b4])), 12.5 s in the same lane order on an ARM cpu node; within 2.5x of the lanes' 60 s
# pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
@pytest.mark.timeout(240)
@pytest.mark.parametrize("blocked", [False, True], ids=["writer-only-text", "prompt-blocked"])
def test_two_rank_reasoner_text_is_generated_everywhere_and_written_by_the_writer(
    tmp_path: Path, blocked: bool
) -> None:
    _request(tmp_path, model_mode="reasoner", prompt="A red cube?" if blocked else "What color is the cube?", seed=4)
    scenario: dict[str, Any] = {"request": "sample.json"}
    if blocked:
        scenario["failure"] = "text_guardrail"
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    first = tmp_path / "out-0" / "sample"
    assert rank0["calls"] == [] == rank1["calls"]
    if blocked:
        # The writer checks the verbatim prompt inside the prepare vote: it raises its own rejection, the
        # peer the original cross-rank message with the same stage and sample; no rank reaches generation.
        for rank, report in ((0, rank0), (1, rank1)):
            assert "results" not in report
            assert report["error"]["type"] == "ValueError" and report["cause"] == "GuardrailBlockedError"
            assert report["error"]["message"] == "Error generating sample 'sample': " + (
                f"Guardrail blocked prompt '{first}'"
                if rank == 0
                else "Guardrail blocked generation on another GPU rank."
            )
            assert (report["error"]["stage"], report["error"]["sample_name"]) == ("text_guardrail", str(first))
            assert report["reasoner_seeds"] == []
        assert rank0["files"] == [
            "inference_config.json",
            "sample/sample_args.json",
            "sample/sample_outputs.json",
            "setup_args.json",
        ]
        assert _receipt(first)["status"] == "error" and not (first / "reasoner_text.txt").exists()
    else:
        assert "error" not in rank0 and "error" not in rank1
        # Every rank generates the same seeded text (the AR loop is collective); only the writer checks,
        # writes and returns it.
        assert rank0["reasoner_seeds"] == rank1["reasoner_seeds"] == [4]
        assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
        assert rank0["files"] == [
            "inference_config.json",
            "sample/reasoner_text.txt",
            "sample/sample_args.json",
            "sample/sample_outputs.json",
            "setup_args.json",
        ]
        assert (first / "reasoner_text.txt").read_text() == "a blue cube"
        assert _receipt(first)["outputs"][0]["content"] == {"reasoner_text": "a blue cube"}
    assert rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


# ---- tracked change post-merge follow-ups (liangf, notes 77080785 and 77080804 on the landed tree e0ba858f5d2):
# the adopted-group device check and the guardrail construction are voted before any rank goes on alone ----


@pytest.mark.timeout(240)
def test_two_rank_asymmetric_device_validity_aborts_every_rank(tmp_path: Path) -> None:
    """Only rank 1 rejects ``--device cuda:0`` (it is bound to cuda:1): both ranks leave through the vote."""
    _request(tmp_path, seed=4)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "device": "cuda:0", "current_device": [0, 1]})
    assert rank1["error"] == {
        "type": "ValueError",
        "message": "With an existing process group each rank runs on its current device (cuda:1); "
        "--device cuda:0 names another GPU. Pass --device cuda or cuda:1.",
        "stage": None,
        "sample_name": None,
    }
    # The valid rank does not continue into parallelism resolution, the setup vote or any write.
    assert rank0["error"]["type"] == "RuntimeError" and rank0["error"]["message"] == "A different GPU rank failed."
    assert "resolution" not in rank0 and "resolution" not in rank1
    assert "results" not in rank0 and "results" not in rank1
    assert rank0["calls"] == rank1["calls"] == [] and rank0["files"] == rank1["files"] == []


@pytest.mark.timeout(240)
def test_two_rank_guardrail_construction_failure_aborts_every_rank_before_loading(tmp_path: Path) -> None:
    """Rank 1 cannot build its guardrail runners: both ranks stop in the vote and no rank starts loading."""
    _request(tmp_path, seed=4)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "cold_load": True, "guardrail_create_fails": 1})
    assert rank1["error"]["type"] == "RuntimeError"
    assert rank1["error"]["message"] == "guardrail construction failed on rank 1"
    assert rank0["error"]["type"] == "RuntimeError" and rank0["error"]["message"] == "A different GPU rank failed."
    # Both ranks resolved the mesh and voted the setup document, then stopped: no loader call, no generation,
    # and only the run-level document that precedes the guardrail vote exists, on rank 0.
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 1, 2]}
    assert rank0["load_calls"] == rank1["load_calls"] == 0
    assert rank0["calls"] == rank1["calls"] == []
    assert rank0["files"] == ["setup_args.json"] and rank1["files"] == []
    assert "results" not in rank0 and "results" not in rank1


# ---- RF-031-b: sample sharding over replicas, padding batches, the original greedy packing and batch
# validation, the writer-gated decode of the loaded path and the three batching options ----


def _packing_sample(name: str, **fields: Any) -> SimpleNamespace:
    """A built sample as the packer and the token estimate read it (no model work, no request defaults)."""
    values: dict[str, Any] = {
        "name": name,
        "num_outputs": 1,
        "model_mode": ModelMode.TEXT2VIDEO,
        "editing_instruction": None,
        "num_frames": 25,
        "vision_size": (320, 192),
        "max_pixels": 320 * 192,
    }
    values.update(fields)
    return SimpleNamespace(**values)


def test_packed_batches_follow_the_original_token_estimate_and_greedy_loop() -> None:
    # The Nano published values: VAE stride 16, patch 2 (d = 32), temporal compression 4.
    settings = OmegaConf.create(
        {
            "tokenizer": {"spatial_compression_factor": 16, "temporal_compression_factor": 4},
            "diffusion_expert_config": {"patch_spatial": 2},
        }
    )

    def estimate(sample: Any) -> int:
        return batching.vision_token_estimate(sample, settings)

    def pack(items: list[Any], **budget: Any) -> list[list[str]]:
        batches = batching.iter_packed_batches(items, num_tokens=estimate, **budget)
        return [[sample.name for sample in batch] for batch in batches]

    t2v = _packing_sample("t2v")  # (192 // 32) * (320 // 32) * (1 + 24 // 4) = 6 * 10 * 7
    v2v = _packing_sample("v2v", model_mode=ModelMode.VIDEO2VIDEO)  # without an instruction: the bucket form
    i2i = _packing_sample(  # the bucket form: 8 * 8 * 1
        "i2i", model_mode=ModelMode.IMAGE2IMAGE, num_frames=1, vision_size=(256, 256), editing_instruction="Blue."
    )
    edit = _packing_sample("edit", model_mode=ModelMode.VIDEO2VIDEO, editing_instruction="Blue.")  # 2 * 60 * 7
    reasoner = _packing_sample("reasoner", model_mode=ModelMode.REASONER, vision_size=None)
    assert [estimate(sample) for sample in (t2v, v2v, i2i, edit)] == [420, 420, 64, 840]
    # A budget of 900 separates the two formulas: the I2I bucket (64) fits beside the video-editing sample
    # only if that one were counted by its bucket (420) instead of the original's max_pixels form (840).
    assert pack([i2i, edit], max_model_len=900, max_num_seqs=None) == [["i2i"], ["edit"]]
    assert pack([i2i, v2v], max_model_len=900, max_num_seqs=None) == [["i2i", "v2v"]]
    # Greedy and order preserving; an item above the budget is emitted alone; a reasoner sample always alone.
    assert pack([t2v, i2i, edit, i2i, reasoner, i2i, i2i], max_model_len=500, max_num_seqs=None) == [
        ["t2v", "i2i"],
        ["edit"],
        ["i2i"],
        ["reasoner"],
        ["i2i", "i2i"],
    ]
    assert pack([edit, t2v], max_model_len=500, max_num_seqs=None) == [["edit"], ["t2v"]]
    assert pack([t2v, i2i, reasoner, reasoner, v2v], max_model_len=None, max_num_seqs=2) == [
        ["t2v", "i2i"],
        ["reasoner"],
        ["reasoner"],
        ["v2v"],
    ]
    assert pack([t2v, v2v, i2i], max_model_len=None, max_num_seqs=1) == [["t2v"], ["v2v"], ["i2i"]]
    assert pack([], max_model_len=None, max_num_seqs=1) == []


def test_max_num_seqs_packs_samples_into_one_call_with_per_sample_geometry(tmp_path: Path) -> None:
    pipeline = _BatchPipeline(_snapshot(tmp_path))
    request = _request(tmp_path, seed=4, num_outputs=3)
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, max_num_seqs=2)
    assert [result.status for result in results] == ["success"] * 3
    # Outputs 0 and 1 form one call with two prompts and per-sample geometry lists; output 2 is a batch of
    # its own and keeps the single-sample call (scalar geometry, as every earlier node pins it).
    assert len(pipeline.calls) == 2
    first, second = pipeline.calls
    assert first["prompts"] == [
        (
            "A red cube. This image is of 256x256 resolution."
            if _PUBLIC_INFERENCE_CAPTIONS
            else "A red cube.\n\nMeta: This image is of 256x256 resolution."
        )
    ] * 2 and first["seed"] == [
        4,
        5,
    ]
    assert (first["height"], first["width"], first["num_frames"], first["fps"]) == (
        [256, 256],
        [256, 256],
        [1, 1],
        [24, 24],
    )
    assert first["conditioning_images"] == [None, None] and len(first["negative_prompts"]) == 2
    assert first["num_steps"] == 50 and first["guidance"] == 4.0 and first["use_batched_cfg"] is False
    assert "condition_frame_indexes_vision" not in first and "editing_sources" not in first
    assert second["seed"] == [6]
    assert (second["height"], second["width"], second["num_frames"], second["fps"]) == (256, 256, 1, 24)
    for index, result in enumerate(results):
        directory = tmp_path / "out" / "sample" / str(index)
        assert result.outputs[0].files == [directory / "vision.jpg"]
        receipt = _receipt(directory)
        assert receipt["status"] == "success" and receipt["args"]["seed"] == 4 + index
        assert json.loads((directory / "sample_args.json").read_text())["seed"] == 4 + index
    # The token budget packs the same three 256x256 images (8 * 8 vision tokens each at d = 32) two and one.
    settings = pipeline.snapshot.config["model"]["config"]
    settings["tokenizer"]["spatial_compression_factor"] = 16
    settings["diffusion_expert_config"] = {"patch_spatial": 2}
    pipeline.calls.clear()
    results = runner.run_inference(
        [request], tmp_path / "tokens", pipeline=pipeline, max_model_len=128, max_num_seqs=None
    )
    assert [result.status for result in results] == ["success"] * 3
    assert [call["seed"] for call in pipeline.calls] == [[4, 5], [6]]


@pytest.mark.parametrize(
    "first,second,message",
    [
        ({}, {"guidance": 6.0}, "Attribute 'guidance' is not the same for all samples: [4.0, 6.0]"),
        ({}, {"num_steps": 20}, "Attribute 'num_steps' is not the same for all samples: [50, 20]"),
        (
            {},
            {"num_frames": 5, "num_steps": 50, "guidance": 4.0, "shift": 3.0},
            "Attribute 'media' is not the same for all samples: ['image', 'video']",
        ),
        (
            {"num_frames": 5},
            {"num_frames": 5, "vision_path": "cube.png"},
            "Attribute 'conditioning' is not the same for all samples: ['unconditioned', 'conditioned']",
        ),
        (
            {},
            {"system_prompt": "Answer briefly."},
            "Attribute 'system_prompt' is not the same for all samples: [None, 'Answer briefly.']",
        ),
        (
            {},
            {"negative_prompt_keep_metadata": False},
            "Attribute 'has_negative_prompt' is not the same for all samples: [True, False]",
        ),
    ],
    ids=[
        "guidance",
        "num-steps",
        "image-with-video",
        "conditioned-with-unconditioned",
        "system-prompt",
        "negative-prompt-presence",
    ],
)
def test_packed_batch_the_original_could_not_merge_is_rejected_before_loading(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, Any],
    second: dict[str, Any],
    message: str,
) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "cube.png")
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    monkeypatch.setattr(
        loading_pipeline, "load_mot_inference", lambda *args, **kwargs: pytest.fail("rejected before loading")
    )
    monkeypatch.setattr(inferencer, "_save_vision", lambda video, path, **kwargs: [path])
    base = {"prompt": "A red cube.", "num_frames": 1}
    path = _requests(
        tmp_path, {"name": "first", **base, **first, "seed": 4}, {"name": "second", **base, **second, "seed": 5}
    )
    standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    with pytest.raises(ValueError) as rejected:
        standalone.run([path], tmp_path / "out", max_num_seqs=2)
    # The original's attribute wording, raised in the build vote: no model, no sample document, no receipt.
    assert str(rejected.value) == message
    assert standalone.executor is None and pipeline.calls == []
    written = [str(file.relative_to(tmp_path / "out")) for file in sorted((tmp_path / "out").rglob("*"))]
    assert written == []
    # One sample per batch (the default budget) generates both requests as before.
    monkeypatch.setattr(loading_pipeline, "load_mot_inference", lambda *args, **kwargs: pipeline)
    results = standalone.run([path], tmp_path / "ok")
    assert [result.status for result in results] == ["success", "success"] and len(pipeline.calls) == 2


@pytest.mark.parametrize(
    "options,message",
    [
        ({"max_num_seqs": None}, "Either max_model_len or max_num_seqs must be set"),
        ({"max_model_len": 4096}, "Either max_model_len or max_num_seqs must be set, not both"),
    ],
    ids=["neither", "both"],
)
def test_packing_budget_is_exactly_one_before_any_write(
    tmp_path: Path, pipeline: RecordingPipeline, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError) as rejected:
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, **options)
    assert str(rejected.value) == message
    assert pipeline.calls == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("cfgp_size,batched", [(1, True), (2, False)], ids=["cfgp1-batched", "cfgp2-disabled"])
def test_batched_cfg_yields_to_cfg_parallelism_with_the_original_warning(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, cfgp_size: int, batched: bool
) -> None:
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    warnings: list[str] = []
    monkeypatch.setattr(inferencer.log, "warning", lambda message, *args, **kwargs: warnings.append(message))
    result = runner.run_inference(
        [_request(tmp_path, seed=4)], tmp_path / "out", pipeline=pipeline, cfgp_size=cfgp_size, use_batched_cfg=True
    )[0]
    assert result.status == "success"
    # The keyword reaches the executor cleared under CFG parallelism, with the original setup warning.
    assert pipeline.calls[0]["use_batched_cfg"] is batched
    message = "CFG parallelism takes precedence over batched CFG; disabling batched CFG."
    assert warnings.count(message) == (0 if batched else 1)


def test_reasoner_samples_are_packed_one_per_batch(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path, model_mode="reasoner", prompt="What color is the cube?", seed=4, num_outputs=2)
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, max_num_seqs=2)
    # Two single-sample batches under a budget of two: two sequential decodes, two receipts, no vision call.
    assert [call["seed"] for call in pipeline.net.calls] == [4, 5] and pipeline.calls == []
    assert [result.status for result in results] == ["success", "success"]
    assert [_receipt(tmp_path / "out" / "sample" / str(index))["status"] for index in range(2)] == ["success"] * 2


_BATCHING_OPTIONS = ("max_model_len", "max_num_seqs", "use_batched_cfg")


def test_cli_parses_batching_flags_and_forwards_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    defaults = tyro.cli(runner.InferenceArgs, args=argv)
    assert [getattr(defaults, name) for name in _BATCHING_OPTIONS] == [None, 1, "auto"]
    # The original form: a token budget replaces the sequence budget (``--max-num-seqs None``).
    flags = ["--max-num-seqs", "None", "--max-model-len", "4096", "--use-batched-cfg", "on"]
    options = tyro.cli(runner.InferenceArgs, args=[*argv, *flags])
    assert [getattr(options, name) for name in _BATCHING_OPTIONS] == [4096, None, "on"]
    assert tyro.cli(runner.InferenceArgs, args=[*argv, "--max-num-seqs", "3"]).max_num_seqs == 3

    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda input_paths, output_dir, **kwargs: recorded.update(kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, *flags])
    runner.main()
    assert {name: recorded[name] for name in _BATCHING_OPTIONS} == {
        "max_model_len": 4096,
        "max_num_seqs": None,
        "use_batched_cfg": "on",
    }


_REPLICA_T2I_TREES = {
    0: [
        "a/sample_args.json",
        "a/sample_outputs.json",
        "a/vision.jpg",
        "c/sample_args.json",
        "c/sample_outputs.json",
        "c/vision.jpg",
        "inference_config.json",
        "setup_args.json",
    ],
    1: ["b/sample_args.json", "b/sample_outputs.json", "b/vision.jpg"],
}


@pytest.mark.timeout(240)
@pytest.mark.parametrize("fail_batch", [None, [0, 1]], ids=["all-succeed", "writer-fails-in-its-second-batch"])
def test_two_rank_replicas_shard_the_samples_and_pad_the_short_replica(
    tmp_path: Path, fail_batch: list[int] | None
) -> None:
    request = _requests(
        tmp_path,
        *(
            {"name": name, "prompt": "A red cube.", "num_frames": 1, "seed": seed}
            for name, seed in zip("abc", (4, 5, 6))
        ),
    )
    scenario = {"request": request.name, "cp_size": 1, "cfgp_size": 1, "fail_batch": fail_batch}
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    # cp 1, cfgp 1 on two ranks: two replicas of one rank. Replica 0 takes samples 0 and 2, replica 1 sample 1
    # and then one padding batch (sample 0's keywords, written nowhere): the per-batch call counts agree.
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 1, 1]}
    assert [call["seed"] for call in rank0["calls"]] == [[4], [6]]
    assert [call["seed"] for call in rank1["calls"]] == [[5], [4]]
    assert rank1["batch_calls"][1] == rank0["batch_calls"][0]
    assert rank0["latent_calls"] == rank1["latent_calls"] == []
    if fail_batch is None:
        assert "error" not in rank0 and "error" not in rank1
        assert rank0["results"] == [["a", "success", None], ["c", "success", None]]
        assert rank1["results"] == [["b", "success", None]]
        assert rank0["files"] == _REPLICA_T2I_TREES[0] and rank1["files"] == _REPLICA_T2I_TREES[1]
    else:
        # Rank 0 fails in its second real batch while rank 1 generates its padding batch: rank 1 learns of it
        # at the generation vote and both ranks leave through the receipt vote (rank 0 with its error, rank 1
        # with the peer error); the padding batch leaves no receipt, the first batches keep theirs.
        assert "results" not in rank0 and "results" not in rank1
        assert (rank0["error"]["type"], rank0["error"]["message"]) == (
            "ValueError",
            "Error generating sample 'c': decode failed on rank 0 in batch 1",
        )
        # Rank 1 was on its padding batch (no sample of its own): the wrapper names the padding batch.
        assert (rank1["error"]["type"], rank1["error"]["message"]) == (
            "ValueError",
            "Error generating the padding batch: A different GPU rank failed.",
        )
        assert _receipt(tmp_path / "out-0" / "a")["status"] == "success"
        receipt = _receipt(tmp_path / "out-0" / "c")
        assert receipt["status"] == "error"
        assert receipt["message"] == "Error generating sample 'c': decode failed on rank 0 in batch 1"
        assert not (tmp_path / "out-0" / "c" / "vision.jpg").exists()
        assert rank1["files"] == _REPLICA_T2I_TREES[1]
    assert not (tmp_path / "out-1" / "padding").exists() and not (tmp_path / "out-1" / "a").exists()
    assert rank0["initialized"] and rank1["initialized"]


# Budget only (RF-032-4 VTC-276): 27.2 s in the shadow CI's [b4] lane order on the x86 pod (junit of job 532688360
# (pipeline 79844258, lane [b4])), 12.5 s in the same lane order on an ARM cpu node; within 2.5x of the lanes' 60 s
# pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
@pytest.mark.timeout(240)
@pytest.mark.parametrize("loaded", [True, False], ids=["runner-loaded", "supplied"])
def test_two_rank_loaded_path_decodes_on_the_writer_only(tmp_path: Path, loaded: bool) -> None:
    _request(tmp_path, seed=4)
    scenario = {"request": "sample.json", "cp_size": 2, "cfgp_size": 1, "cold_load": loaded}
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    assert "error" not in rank0 and "error" not in rank1
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 2, 1]}
    assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
    assert rank0["files"] == _RANK0_T2I_TREE and rank1["files"] == []
    if loaded:
        # On the runner-loaded executor only the writer decodes (generate); the other rank of the replica
        # samples the latents with the same keywords (generate_latents) and writes nothing.
        assert rank0["load_calls"] == rank1["load_calls"] == 1
        assert len(rank0["calls"]) == 1 and rank0["latent_calls"] == []
        assert rank1["calls"] == [] and len(rank1["latent_calls"]) == 1
        assert rank1["latent_calls"][0] == rank0["batch_calls"][0]
    else:
        # A supplied executor keeps generate (decode) on every rank, as its RF-030/RF-031-a callers expect.
        assert rank0["calls"] == rank1["calls"] and len(rank0["calls"]) == 1
        assert rank0["latent_calls"] == rank1["latent_calls"] == []
    assert rank0["initialized"] and rank1["initialized"]


@pytest.mark.timeout(240)
def test_two_rank_mismatched_packed_batch_is_rejected_before_loading(tmp_path: Path) -> None:
    request = _requests(
        tmp_path,
        {"name": "g4", "prompt": "A red cube.", "num_frames": 1, "seed": 4},
        {"name": "g6", "prompt": "A red cube.", "num_frames": 1, "seed": 5, "guidance": 6.0},
    )
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": request.name, "cold_load": True, "max_num_seqs": 2})
    # Both samples land in one batch of the single replica; the mismatch is judged in the build vote on every
    # rank, with the original wording: no loader call, no sample document, no receipt, no media.
    for report in (rank0, rank1):
        assert "results" not in report
        assert (report["error"]["type"], report["error"]["message"]) == (
            "ValueError",
            "Attribute 'guidance' is not the same for all samples: [4.0, 6.0]",
        )
        assert report["load_calls"] == 0 and report["calls"] == [] and report["latent_calls"] == []
    assert rank0["files"] == rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


@pytest.mark.timeout(240)
def test_two_rank_throughput_preset_forms_one_replica_per_rank(tmp_path: Path) -> None:
    _request(tmp_path, seed=4, num_outputs=2)
    rank0, rank1 = _run_two_ranks(tmp_path, {"request": "sample.json", "parallelism_preset": "throughput"})
    assert "error" not in rank0 and "error" not in rank1
    # throughput resolves (dp_shard, 1, 1) = (1, 1, 1) without CUDA and is accepted on WORLD_SIZE 2 (the
    # step-1 single-replica gate is gone): two replicas, each rank the writer of its own output.
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 1, 1]}
    assert [call["seed"] for call in rank0["calls"]] == [[4]] and [call["seed"] for call in rank1["calls"]] == [[5]]
    assert rank0["results"] == [["sample", "success", None]] == rank1["results"]
    assert rank0["files"] == _RANK0_T2I_TREE_TWO_OUTPUTS and rank1["files"] == _RANK1_T2I_TREE
    assert rank0["initialized"] and rank1["initialized"]


@pytest.mark.timeout(240)
def test_two_rank_reasoner_and_vision_samples_cannot_share_several_replicas(tmp_path: Path) -> None:
    request = _requests(
        tmp_path,
        {"name": "text", "model_mode": "reasoner", "prompt": "Describe.", "seed": 4},
        {"name": "image", "prompt": "A red cube.", "num_frames": 1, "seed": 5},
    )
    scenario = {"request": request.name, "cold_load": True, "cp_size": 1, "cfgp_size": 1}
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    # The reasoner decode is a collective of every rank: a set mixing it with vision samples over two replicas
    # is rejected in the build vote on every rank, before any loader call (the original hangs on such sets).
    for report in (rank0, rank1):
        assert "results" not in report
        assert report["error"]["type"] == "ValueError"
        assert report["error"]["message"].startswith("Reasoner and vision samples cannot share a run over several")
        assert report["load_calls"] == 0 and report["calls"] == [] and report["reasoner_seeds"] == []
    assert rank0["files"] == rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


# ---- tracked change review follow-up (Greptile note 77144629): an all-reasoner set over several replicas shares one decode
# limit, since every decode step is a collective of every rank up to that limit ----


# Budget only (RF-032-4 VTC-278): 26.2 s in the shadow CI's [b4] lane order on the x86 pod (junit of job 532688360
# (pipeline 79844258, lane [b4])), 12.4 s in the same lane order on an ARM cpu node; within 2.5x of the lanes' 60 s
# pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
@pytest.mark.timeout(240)
@pytest.mark.parametrize("equal", [False, True], ids=["limits-2-and-100", "equal-limits"])
def test_two_rank_reasoner_replicas_must_share_the_decode_limit(tmp_path: Path, equal: bool) -> None:
    request = _requests(
        tmp_path,
        {"name": "a", "model_mode": "reasoner", "prompt": "Describe.", "seed": 4, "max_new_tokens": 2},
        {"name": "b", "model_mode": "reasoner", "prompt": "Explain.", "seed": 5, "max_new_tokens": 2 if equal else 100},
    )
    scenario = {"request": request.name, "cold_load": True, "cp_size": 1, "cfgp_size": 1}
    rank0, rank1 = _run_two_ranks(tmp_path, scenario)
    assert rank0["resolution"] == rank1["resolution"] == {"world_size": 2, "degrees": [1, 1, 1]}
    if equal:
        # Two one-rank replicas, one reasoner sample each, decoded with the same limit in lockstep; each
        # replica's writer writes its own sample.
        assert "error" not in rank0 and "error" not in rank1
        assert rank0["load_calls"] == rank1["load_calls"] == 1
        assert rank0["reasoner_seeds"] == [4] and rank1["reasoner_seeds"] == [5]
        assert rank0["reasoner_limits"] == rank1["reasoner_limits"] == [2]
        assert rank0["results"] == [["a", "success", None]] and rank1["results"] == [["b", "success", None]]
        assert rank0["files"] == [
            "a/reasoner_text.txt",
            "a/sample_args.json",
            "a/sample_outputs.json",
            "inference_config.json",
            "setup_args.json",
        ]
        assert rank1["files"] == ["b/reasoner_text.txt", "b/sample_args.json", "b/sample_outputs.json"]
    else:
        # The limits differ: rejected in the build vote on every rank with the original attribute wording, before
        # any loader call, sample document or receipt (the original decodes such sets out of step and hangs).
        for report in (rank0, rank1):
            assert "results" not in report
            assert report["error"]["type"] == "ValueError"
            assert report["error"]["message"].startswith(
                "Attribute 'max_new_tokens' is not the same for all samples: [2, 100]"
            )
            assert report["load_calls"] == 0 and report["calls"] == [] and report["reasoner_seeds"] == []
        assert rank0["files"] == rank1["files"] == []
    assert rank0["initialized"] and rank1["initialized"]


# ---- review decision D-FP8-FSDP ("match legacy"): a published ModelOpt FP8 checkpoint with dp_shard > 1 is
# rejected on the standalone route before loading, as the original model construction did ----


@pytest.mark.timeout(360)
@pytest.mark.parametrize(
    ("world_size", "dp_shard_size"), [(4, 2), (2, 1)], ids=["world-4-dp-shard-2-rejected", "dp-shard-1-accepted"]
)
# Budget only (RF-032-4 VTC-273): 38.2 s over 2 parameters in the shadow CI's [b4] lane order on the x86 pod (junit of
# job 532688360 (pipeline 79844258, lane [b4])), 13.0 s in the same lane order on an ARM cpu node; within 2.5x of the
# lanes' 60 s pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
def test_modelopt_fp8_with_dp_shard_is_rejected_before_loading_like_the_original(
    tmp_path: Path, world_size: int, dp_shard_size: int
) -> None:
    _request(tmp_path, seed=4)
    # The stand-in snapshot reads the publication's data-only declaration (the form the FP8 loader tests write).
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quant_method": "modelopt", "quant_algo": "FP8"}))
    scenario = {
        "request": "sample.json",
        "cold_load": True,
        "parallelism_preset": "throughput",
        "dp_shard_size": dp_shard_size,
        "world_size": world_size,
    }
    reports = _run_two_ranks(tmp_path, scenario)
    assert len(reports) == world_size
    assert all(
        report["resolution"] == {"world_size": world_size, "degrees": [dp_shard_size, 1, 1]} for report in reports
    )
    if dp_shard_size > 1:
        # Rejected in the setup vote on every rank, right after the snapshot is resolved: the original
        # message, no loader call, no sample document or receipt; no rank has published setup metadata.
        for report in reports:
            assert "results" not in report
            assert (report["error"]["type"], report["error"]["message"]) == (
                "ValueError",
                "ModelOpt FP8 checkpoints are not supported for DP sharded models.",
            )
            assert report["load_calls"] == 0 and report["calls"] == [] and report["latent_calls"] == []
        assert reports[0]["files"] == []
        assert all(report["files"] == [] for report in reports[1:])
    else:
        # dp_shard 1: the same publication loads and runs (two one-rank replicas; the second runs the padding
        # batch of the single request and writes nothing).
        rank0, rank1 = reports
        assert "error" not in rank0 and "error" not in rank1
        assert rank0["load_calls"] == rank1["load_calls"] == 1
        assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
        assert rank0["files"] == _RANK0_T2I_TREE and rank1["files"] == []
    assert all(report["initialized"] for report in reports)


# ---- tracked change review follow-up (Greptile note 77154376 on executor.py:595): the executor reduces its per-step CFG
# decision and its step count over the FSDP shard group, while the ranks of one replica (cp * cfgp) must agree on a
# step's forwards; a shard group that cuts a replica is rejected before loading ----


@pytest.mark.parametrize(
    ("dp_shard_size", "cp_size", "cfgp_size", "expected"),
    [
        (1, 1, 1, True),
        (1, 2, 2, True),  # latency on 4 ranks
        (3, 1, 1, True),  # throughput: one-rank replicas inside every shard group
        (2, 1, 2, True),  # shard group = replica
        (4, 2, 1, True),  # T7: two replicas per shard group
        (2, 2, 2, True),  # two shard groups per replica
        (8, 2, 2, True),
        (3, 1, 2, False),  # WORLD 6: shard groups {0,1,2} {3,4,5} cut replica {2,3}
        (3, 2, 1, False),  # the same with CP ranks
        (2, 3, 1, False),
        (6, 4, 1, False),
    ],
)
def test_shard_groups_respect_replicas_predicate(
    dp_shard_size: int, cp_size: int, cfgp_size: int, expected: bool
) -> None:
    assert batching.shard_groups_respect_replicas(dp_shard_size, cp_size, cfgp_size) is expected


_SHARD_GROUP_RULE = "the FSDP shard group must hold whole replicas or lie inside one replica"


@pytest.mark.parametrize(
    "world_size,overrides,expected",
    [
        (
            "6",
            {"parallelism_preset": "throughput", "dp_shard_size": 3, "cfgp_size": 2},
            f"dp_shard_size(3) with cp_size(1) * cfgp_size(2): {_SHARD_GROUP_RULE}",
        ),
        (
            "6",
            {"parallelism_preset": "throughput", "dp_shard_size": 3, "cp_size": 2},
            f"dp_shard_size(3) with cp_size(2) * cfgp_size(1): {_SHARD_GROUP_RULE}",
        ),
        ("8", {"dp_shard_size": 2, "cp_size": 2, "cfgp_size": 2}, (2, 2, 2)),
        ("4", {"parallelism_preset": "throughput", "dp_shard_size": 4, "cp_size": 2}, (4, 2, 1)),  # T7
        ("4", {"dp_shard_size": 2, "cfgp_size": 2}, (2, 2, 2)),  # round 2 (latency fills cp = 2)
        ("4", {"parallelism_preset": "throughput", "dp_shard_size": 2}, (2, 1, 1)),  # T1
    ],
    ids=[
        "W6-dp3-cfgp2-rejected",
        "W6-dp3-cp2-rejected",
        "W8-dp2-cp2-cfgp2",
        "W4-dp4-cp2-T7",
        "W4-dp2-cfgp2-round2",
        "W4-dp2-T1",
    ],
)
def test_parallelism_resolution_keeps_the_shard_groups_aligned_with_the_replicas(
    monkeypatch: pytest.MonkeyPatch, world_size: str, overrides: dict[str, Any], expected: Any
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(inferencer, "_get_device_memory_bytes", lambda: pytest.fail("no device memory query on CPU"))
    if isinstance(expected, tuple):
        assert _resolve(monkeypatch, world_size, **overrides) == expected
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            _resolve(monkeypatch, world_size, **overrides)


def test_supplied_executor_mesh_must_keep_the_shard_groups_aligned_with_the_replicas(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller's group of six ranks (named by WORLD_SIZE; one rank stands in here) with a supplied executor whose real
    mesh is dp_shard 3 over replicas of cfgp 2: the mesh tiles the world but its shard groups cut a replica."""
    monkeypatch.setenv("WORLD_SIZE", "6")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        inferencer, "_init_distributed", lambda: pytest.fail("an initialized group is adopted, not re-created")
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'gloo-init'}", rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        supplied = _ExecutorWithMesh(pipeline, dp_shard=3, cp_size=1, cfgp_size=2)
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"dp_shard_size(3) with cp_size(1) * cfgp_size(2) of the supplied executor: {_SHARD_GROUP_RULE}"
            ),
        ):
            runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=supplied, device="cpu")
        # Rejected before any write or request resolution.
        assert pipeline.calls == [] and not (tmp_path / "out").exists()

        # dp_shard 2 over the same replicas (shard group = replica) passes both mesh gates: the run goes on to
        # the request view.
        def view_reached(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("request view reached")

        monkeypatch.setattr(inferencer, "_request_view", view_reached)
        aligned = _ExecutorWithMesh(pipeline, dp_shard=2, cp_size=1, cfgp_size=2)
        with pytest.raises(RuntimeError, match="request view reached"):
            runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=aligned, device="cpu")
        assert dist.is_initialized()
    finally:
        dist.destroy_process_group()
    assert pipeline.calls == []


def _flat_layout(root: Path, *, diffusers: bool = False) -> Path:
    root.mkdir(parents=True)
    (root / "model.safetensors.index.json").write_text("{}")
    if diffusers:
        (root / "transformer").mkdir()
        (root / "transformer" / "config.json").write_text("{}")
    return root


@pytest.mark.parametrize("legacy_cache", [False, True], ids=["cold", "cached-without-geometry-captions"])
def test_flat_export_is_converted_once_with_the_published_snapshot_of_its_registry_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_cache: bool
) -> None:
    from cosmos_framework.inference import runner
    from cosmos_framework.tools.export.hf_snapshot import write_root_config

    flat = _flat_layout(tmp_path / "flat")
    base = _flat_layout(tmp_path / "base", diffusers=True)
    root = {"model": {"config": {}}, "per_view_captions": True}
    (base / "config.json").write_text(json.dumps(root))
    (flat / "config.json").write_text(json.dumps({**root, "generation_geometry_captions": True}))
    if legacy_cache:
        # The pre-versioning cache held a completed snapshot with the old root metadata.
        key = f"{flat.resolve()}|{base.resolve()}|{runner._flat_export_fingerprint(flat)}"
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        stale = tmp_path / "cache" / "diffusers" / f"nvidia--Cosmos3-Nano-{digest}"
        stale.mkdir(parents=True)
        (stale / "config.json").write_text(json.dumps(root))
        (stale / "export_summary.json").write_text("{}")

    requested: list[tuple[str, str | None, bool]] = []
    commands: list[list[str]] = []

    def from_pretrained(source: str, *, revision: str | None = None, local_files_only: bool = False) -> Any:
        requested.append((source, revision, local_files_only))
        return SimpleNamespace(path=base)

    def run(command: list[str], *, env: dict[str, str], check: bool) -> None:
        commands.append(command)
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        write_root_config(base, output, None, input_root=json.loads((flat / "config.json").read_text()))
        (output / "export_summary.json").write_text("{}")

    monkeypatch.setattr(runner.DiffusersSnapshot, "from_pretrained", from_pretrained)
    monkeypatch.setattr(runner.subprocess, "run", run)
    setup = SimpleNamespace(checkpoint_path="Cosmos3-Nano", checkpoint_cache_dir=tmp_path / "cache")

    first = runner._diffusers_from_flat_export(setup, flat, flat_export_base=None, revision=None, local_files_only=True)
    second = runner._diffusers_from_flat_export(
        setup, str(flat), flat_export_base=None, revision=None, local_files_only=True
    )

    assert first is not None
    assert json.loads((first / "config.json").read_text())["generation_geometry_captions"] is True
    assert first == second and (first / "export_summary.json").is_file()
    assert first.parent == tmp_path / "cache" / "diffusers" and first.name.startswith("nvidia--Cosmos3-Nano-")
    assert requested == [("nvidia/Cosmos3-Nano", None, True)] * 2
    assert len(commands) == 1
    assert commands[0][1:3] == ["-m", "cosmos_framework.tools.export.hf_snapshot"]
    assert commands[0][commands[0].index("--checkpoint") + 1] == str(flat)
    assert commands[0][commands[0].index("--base-snapshot") + 1] == str(base)


def test_only_flat_exports_of_registry_names_leave_the_published_route(tmp_path: Path) -> None:
    from cosmos_framework.inference import runner

    diffusers = _flat_layout(tmp_path / "diffusers", diffusers=True)
    flat = _flat_layout(tmp_path / "flat")
    registry = SimpleNamespace(checkpoint_path="Cosmos3-Nano", checkpoint_cache_dir=tmp_path / "cache")

    assert (
        runner._diffusers_from_flat_export(
            registry, diffusers, flat_export_base=None, revision=None, local_files_only=True
        )
        is None
    )
    assert (
        runner._diffusers_from_flat_export(
            registry, "nvidia/Cosmos3-Nano", flat_export_base=None, revision=None, local_files_only=True
        )
        is None
    )
    assert (
        runner._diffusers_from_flat_export(
            registry, tmp_path, flat_export_base=None, revision=None, local_files_only=True
        )
        is None
    )
    with pytest.raises(ValueError, match="set flat_export_base"):
        runner._diffusers_from_flat_export(
            SimpleNamespace(checkpoint_path=str(flat), checkpoint_cache_dir=None),
            flat,
            flat_export_base=None,
            revision=None,
            local_files_only=True,
        )


def test_flat_export_given_by_path_is_converted_with_its_flat_export_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference import runner

    flat = _flat_layout(tmp_path / "flat")
    base = _flat_layout(tmp_path / "base", diffusers=True)
    requested: list[str] = []
    commands: list[list[str]] = []

    def from_pretrained(source: str, *, revision: str | None = None, local_files_only: bool = False) -> Any:
        requested.append(source)
        return SimpleNamespace(path=base)

    def run(command: list[str], *, env: dict[str, str], check: bool) -> None:
        commands.append(command)
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "export_summary.json").write_text("{}")

    monkeypatch.setattr(runner.DiffusersSnapshot, "from_pretrained", from_pretrained)
    monkeypatch.setattr(runner.subprocess, "run", run)
    setup = SimpleNamespace(checkpoint_path=str(flat), checkpoint_cache_dir=tmp_path / "cache")

    output = runner._diffusers_from_flat_export(
        setup, flat, flat_export_base="nvidia/Cosmos3-Super", revision=None, local_files_only=True
    )

    assert output.parent == tmp_path / "cache" / "diffusers" and output.name.startswith("nvidia--Cosmos3-Super-")
    assert requested == ["nvidia/Cosmos3-Super"]
    assert commands[0][commands[0].index("--base-snapshot") + 1] == str(base)


def _document_naming(reasoner: str) -> str:
    return json.dumps({"model": {"config": {"vlm_config": {"model_name": reasoner}}}})


def test_flat_export_given_by_path_is_completed_from_the_snapshot_of_the_reasoner_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference import runner

    flat = _flat_layout(tmp_path / "flat")
    (flat / "config.json").write_text(_document_naming("nvidia/Cosmos3-Nano-Reasoner"))
    base = _flat_layout(tmp_path / "base", diffusers=True)
    requested: list[str] = []

    def from_pretrained(source: str, *, revision: str | None = None, local_files_only: bool = False) -> Any:
        requested.append(source)
        return SimpleNamespace(path=base)

    def run(command: list[str], *, env: dict[str, str], check: bool) -> None:
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "export_summary.json").write_text("{}")

    monkeypatch.setattr(runner.DiffusersSnapshot, "from_pretrained", from_pretrained)
    monkeypatch.setattr(runner.subprocess, "run", run)
    setup = SimpleNamespace(checkpoint_path=str(flat), checkpoint_cache_dir=tmp_path / "cache")

    derived = runner._diffusers_from_flat_export(
        setup, flat, flat_export_base=None, revision=None, local_files_only=True
    )
    named = runner._diffusers_from_flat_export(
        setup, flat, flat_export_base="nvidia/Cosmos3-Super", revision=None, local_files_only=True
    )

    assert derived.name.startswith("nvidia--Cosmos3-Nano-")
    assert named.name.startswith("nvidia--Cosmos3-Super-")  # a base named by the caller is never replaced
    assert requested == ["nvidia/Cosmos3-Nano", "nvidia/Cosmos3-Super"]


def test_flat_export_naming_an_unpublished_reasoner_still_needs_its_base(tmp_path: Path) -> None:
    from cosmos_framework.inference import runner

    flat = _flat_layout(tmp_path / "flat")
    (flat / "config.json").write_text(_document_naming("Qwen/Qwen3-VL-4B-Instruct"))

    with pytest.raises(ValueError, match="names no published reasoner; set flat_export_base"):
        runner._diffusers_from_flat_export(
            SimpleNamespace(checkpoint_path=str(flat), checkpoint_cache_dir=None),
            flat,
            flat_export_base=None,
            revision=None,
            local_files_only=True,
        )


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("supplied", [None, False, True])
def test_supplied_config_preserves_checkpoint_caption_layout(
    tmp_path: Path, pipeline: RecordingPipeline, recorded: bool, supplied: bool | None
) -> None:
    pipeline.snapshot.config["per_view_captions"] = recorded
    view = deepcopy(inferencer._request_view(pipeline.snapshot, None))
    if supplied is None:
        view.pop("per_view_captions", None)
    else:
        view["per_view_captions"] = supplied
    path = tmp_path / "config.json"
    path.write_text(json.dumps(make_inference_document(view)))
    if supplied is not None and supplied != recorded:
        with pytest.raises(ValueError, match="per_view_captions differs"):
            inferencer._request_view(pipeline.snapshot, path)
    else:
        assert inferencer._request_view(pipeline.snapshot, path)["per_view_captions"] is recorded


def test_config_layout_is_retained_when_checkpoint_has_no_recorded_flag(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    pipeline.snapshot.config.pop("per_view_captions", None)
    view = {**inferencer._request_view(pipeline.snapshot, None), "per_view_captions": True}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(make_inference_document(view)))
    assert inferencer._request_view(pipeline.snapshot, path)["per_view_captions"] is True


def test_cli_parses_lora_overlay_flags_and_forwards_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.inference.preprocessing.requests import CheckpointOverrides

    runner_hints = get_type_hints(runner.InferenceArgs, include_extras=True)
    overrides_hints = get_type_hints(CheckpointOverrides, include_extras=True)
    for field_name in (
        "lora_checkpoint_path",
        "lora_credential_path",
        "lora_weights_source",
        "lora_rank",
        "lora_alpha",
        "lora_target_modules",
        "lora_zero_init",
    ):
        assert runner_hints[field_name] == overrides_hints[field_name]

    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out")]
    flags = [
        "--lora-checkpoint-path",
        "s3://bucket/lora/checkpoints/iter_000150",
        "--lora-credential-path",
        str(tmp_path / "lora-access.json"),
        "--lora-weights-source",
        "net",
        "--lora-rank",
        "32",
        "--lora-alpha",
        "32.0",
        "--lora-target-modules",
        "q_proj,v_proj",
    ]
    if not TRAINING:
        with pytest.raises(SystemExit):
            tyro.cli(runner.InferenceArgs, args=[*argv, *flags], console_outputs=False)
        return

    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        runner, "run_inference", lambda input_paths, output_dir, **kwargs: recorded.update(kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", ["inference", *argv, *flags])
    runner.main()
    assert recorded["lora_checkpoint_path"] == "s3://bucket/lora/checkpoints/iter_000150"
    assert recorded["lora_credential_path"] == str(tmp_path / "lora-access.json")
    assert recorded["lora_weights_source"] == "net"
    assert recorded["lora_rank"] == 32
    assert recorded["lora_alpha"] == 32.0
    assert recorded["lora_target_modules"] == "q_proj,v_proj"
    assert recorded["lora_zero_init"] is False


@pytest.mark.parametrize("remote", [False, True])
def test_run_inference_dcp_preserves_lora_overlay_through_create_inferencer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: bool
) -> None:
    """create_inferencer must not drop lora_* fields when it rebuilds CheckpointOverrides from the setup."""
    from cosmos_framework.checkpoint.lora_overlay import LoRAOverlayConfig
    from cosmos_framework.inference.preprocessing import omni_requests
    from cosmos_framework.parallelism import context

    if remote:
        base_path = "s3://bucket/exp/checkpoints/iter_000010000"
    else:
        ckpt_dir = tmp_path / "base_ckpt" / "model"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / ".metadata").write_text("{}")
        (ckpt_dir / "part.distcp").touch()
        base_path = str(ckpt_dir.parent)

    captured_setup: list[OmniSetupArgs] = []

    class _FakeOwner:
        ar_post_saturation_mode = "default"
        attention_io_layout = "sequence_sharded"
        parallelism_preset = "latency"
        _config_view = None
        _setup_args = None

        def run(self, *args: Any, **kwargs: Any) -> list[SampleOutputs]:
            return []

    monkeypatch.setattr(omni_requests, "_get_device_memory_bytes", lambda: 10**12)
    monkeypatch.setattr(context, "_maybe_init_distributed", lambda: None)
    monkeypatch.setattr(
        runner,
        "training_inferencer",
        lambda setup: captured_setup.append(setup) or _FakeOwner(),
    )

    runner.run_inference(
        [_request(tmp_path)],
        tmp_path / "out",
        checkpoint_path=base_path,
        experiment="lora_exp",
        lora_checkpoint_path="s3://bucket/lora/checkpoints/iter_000150",
        lora_credential_path=str(tmp_path / "lora-access.json"),
        lora_weights_source="net",
        lora_rank=32,
        lora_alpha=64.0,
        lora_target_modules="q_proj,k_proj",
        dp_shard_size=1,
        cp_size=1,
        cfgp_size=1,
    )
    assert len(captured_setup) == 1
    overlay = captured_setup[0].build_lora_overlay_config()
    assert overlay == LoRAOverlayConfig(
        checkpoint_path="s3://bucket/lora/checkpoints/iter_000150",
        credential_path=str(tmp_path / "lora-access.json"),
        weights_source="net",
        rank=32,
        alpha=64.0,
        target_modules="q_proj,k_proj",
        zero_init=False,
    )


def test_resolved_setup_dump_omits_lora_options_left_at_their_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``setup_args.json`` is the JSON dump of the resolved setup. Without a LoRA overlay it must not gain lora_*
    keys (an older reader of the file forbids unknown keys); options that are set are written."""
    from cosmos_framework.inference.preprocessing import omni_requests
    from cosmos_framework.parallelism import context

    captured_setup: list[OmniSetupArgs] = []

    class _FakeOwner:
        ar_post_saturation_mode = "default"
        attention_io_layout = "sequence_sharded"
        parallelism_preset = "latency"
        _config_view = None
        _setup_args = None

        def run(self, *args: Any, **kwargs: Any) -> list[SampleOutputs]:
            return []

    monkeypatch.setattr(omni_requests, "_get_device_memory_bytes", lambda: 10**12)
    monkeypatch.setattr(context, "_maybe_init_distributed", lambda: None)
    monkeypatch.setattr(runner, "training_inferencer", lambda setup: captured_setup.append(setup) or _FakeOwner())

    def _resolved_setup_dump(**lora_options: Any) -> dict[str, Any]:
        captured_setup.clear()
        runner.run_inference(
            [_request(tmp_path)],
            tmp_path / "out",
            checkpoint_path="s3://bucket/exp/checkpoints/iter_000010000",
            experiment="exp",
            dp_shard_size=1,
            cp_size=1,
            cfgp_size=1,
            **lora_options,
        )
        assert len(captured_setup) == 1
        return json.loads(captured_setup[0].model_dump_json())

    without_overlay = _resolved_setup_dump()
    assert not [key for key in without_overlay if key.startswith("lora_")]
    assert captured_setup[0].build_lora_overlay_config() is None

    with_overlay = _resolved_setup_dump(
        lora_checkpoint_path="s3://bucket/adapter/checkpoints/iter_000000150", lora_rank=32
    )
    assert {key: value for key, value in with_overlay.items() if key.startswith("lora_")} == {
        "lora_checkpoint_path": "s3://bucket/adapter/checkpoints/iter_000000150",
        "lora_rank": 32,
    }
    assert {key: value for key, value in with_overlay.items() if not key.startswith("lora_")} == without_overlay


def test_create_inferencer_dcp_rebuild_forwards_the_checkpoint_fields_and_the_lora_options_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a DCP path, create_inferencer rebuilds CheckpointOverrides from the same seven setup fields as before
    the LoRA options existed, plus the seven lora_* options. Other setup fields are not forwarded: a
    caller-set ``model_memory_bytes`` is still replaced by the rebuilt checkpoint's value."""
    from cosmos_framework.inference.preprocessing import omni_requests
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
    from cosmos_framework.parallelism import context

    forwarded: list[dict[str, Any]] = []
    real_checkpoint_overrides = runner.CheckpointOverrides

    def _recording_checkpoint_overrides(**kwargs: Any) -> Any:
        forwarded.append(kwargs)
        return real_checkpoint_overrides(**kwargs)

    captured_setup: list[OmniSetupArgs] = []

    class _FakeOwner:
        ar_post_saturation_mode = "default"
        attention_io_layout = "sequence_sharded"
        parallelism_preset = "latency"
        _config_view = None
        _setup_args = None

    monkeypatch.setattr(runner, "CheckpointOverrides", _recording_checkpoint_overrides)
    monkeypatch.setattr(omni_requests, "_get_device_memory_bytes", lambda: 10**12)
    monkeypatch.setattr(context, "_maybe_init_distributed", lambda: None)
    monkeypatch.setattr(runner, "training_inferencer", lambda setup: captured_setup.append(setup) or _FakeOwner())

    runner.create_inferencer(
        OmniSetupOverrides(
            checkpoint_path="s3://bucket/exp/checkpoints/iter_000010000",
            experiment="exp",
            output_dir=tmp_path / "out",
            model_memory_bytes=64 * 2**30,
            dp_shard_size=1,
            cp_size=1,
            cfgp_size=1,
        )
    )
    assert len(forwarded) == 1
    assert set(forwarded[0]) == {
        "checkpoint_path",
        "config_file",
        "experiment",
        "experiment_overrides",
        "credential_path",
        "checkpoint_cache_dir",
        "use_ema_weights",
        "lora_checkpoint_path",
        "lora_credential_path",
        "lora_weights_source",
        "lora_rank",
        "lora_alpha",
        "lora_target_modules",
        "lora_zero_init",
    }
    assert len(captured_setup) == 1
    assert captured_setup[0].model_memory_bytes is None
    assert captured_setup[0].build_lora_overlay_config() is None


def test_create_inferencer_and_requests_reject_invalid_lora_combinations(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides

    # 1. HF published alias with LoRA rejected in create_inferencer else branch.
    hf_setup = OmniSetupOverrides(
        checkpoint_path="nvidia/Cosmos3-Nano",
        output_dir=tmp_path / "out",
        lora_checkpoint_path="/tmp/lora",
    )
    with pytest.raises(ValueError, match="LoRA DCP overlay"):
        runner.create_inferencer(hf_setup)

    # 2. Adopted executor with LoRA rejected in create_inferencer else branch.
    with pytest.raises(ValueError, match="LoRA DCP overlay"):
        runner.create_inferencer(hf_setup, executor=pipeline)

    # 3. DCP + non-MODULE config_file rejected.
    dcp_dir = tmp_path / "dcp_ckpt" / "model"
    dcp_dir.mkdir(parents=True)
    (dcp_dir / ".metadata").write_text("{}")
    (dcp_dir / "part.distcp").touch()
    non_module_cfg = tmp_path / "inference.json"
    non_module_cfg.write_text("{}")
    non_module_setup = OmniSetupOverrides(
        checkpoint_path=str(dcp_dir.parent),
        config_file=str(non_module_cfg),
        output_dir=tmp_path / "out",
        lora_checkpoint_path="/tmp/lora",
    )
    with pytest.raises(ValueError, match="LoRA DCP overlay"):
        runner.create_inferencer(non_module_setup)

    # 4. checkpoint_cache_dir / quantization_method / fsdp_cpu_offload / zero_init+path rejected at validation.
    with pytest.raises(ValueError, match="checkpoint_cache_dir"):
        OmniSetupOverrides(
            checkpoint_path=str(dcp_dir.parent),
            experiment="exp",
            checkpoint_cache_dir=tmp_path / "cache",
            lora_checkpoint_path="/tmp/lora",
        )
    with pytest.raises(ValueError, match="quantization_method"):
        OmniSetupOverrides(
            checkpoint_path=str(dcp_dir.parent),
            experiment="exp",
            quantization_method="fp8",
            lora_checkpoint_path="/tmp/lora",
        )
    with pytest.raises(ValueError, match="fsdp_cpu_offload"):
        OmniSetupOverrides(
            checkpoint_path=str(dcp_dir.parent),
            experiment="exp",
            fsdp_cpu_offload=True,
            lora_checkpoint_path="/tmp/lora",
        )
    with pytest.raises(ValueError, match="cannot be combined with lora_checkpoint_path"):
        OmniSetupOverrides(
            checkpoint_path=str(dcp_dir.parent),
            experiment="exp",
            lora_checkpoint_path="/tmp/lora",
            lora_zero_init=True,
        )
    with pytest.raises(ValueError, match="attention_io_layout='replicated'"):
        OmniSetupOverrides(
            checkpoint_path=str(dcp_dir.parent),
            experiment="exp",
            cp_size=2,
            attention_io_layout="replicated",
            lora_checkpoint_path="/tmp/lora",
        )

    # Positional dataclass order: InferenceArgs appends lora_* after existing main fields.
    from dataclasses import fields as dataclass_fields

    arg_names = [f.name for f in dataclass_fields(runner.InferenceArgs)]
    assert arg_names.index("sample") < arg_names.index("lora_checkpoint_path")


def test_training_inferencer_enforces_post_transform_lora_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.checkpoint.lora_overlay import LoRAOverlayConfig, LoRAOverlaySummary
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
    from cosmos_framework.runtime.manifests import mot_checkpoint
    from cosmos_framework.runtime.transforms.lora import LoraInjectedLinear

    dcp_dir = tmp_path / "dcp_ckpt" / "model"
    dcp_dir.mkdir(parents=True)
    (dcp_dir / ".metadata").write_text("{}")
    (dcp_dir / "part.distcp").touch()

    setup = OmniSetupOverrides(
        checkpoint_path=str(dcp_dir.parent),
        experiment="lora_exp",
        output_dir=tmp_path / "out",
        dp_shard_size=1,
        cp_size=1,
        cfgp_size=1,
        use_torch_compile=False,
        lora_checkpoint_path="/tmp/lora",
    ).build_setup(world_size=1, local_world_size=1, device_memory_bytes=10**12)

    class _DummyNet(torch.nn.Module):
        def __init__(self, with_lora: bool, nonzero_b: bool) -> None:
            super().__init__()
            lin = torch.nn.Linear(4, 4, bias=False)
            self.proj = LoraInjectedLinear(lin, rank=2, alpha=2.0) if with_lora else lin
            if with_lora:
                with torch.no_grad():
                    self.proj.lora_B.weight.fill_(0.5 if nonzero_b else 0.0)

    captured_overlay: list[LoRAOverlayConfig | None] = []

    def _make_fake_loader(
        *, summary: LoRAOverlaySummary | None, with_lora: bool, nonzero_b: bool
    ) -> Callable[..., Any]:
        def _fake_load(*args: Any, lora_overlay: LoRAOverlayConfig | None = None, **kwargs: Any) -> tuple[Any, Any]:
            captured_overlay.append(lora_overlay)
            pipe = SimpleNamespace(
                net=_DummyNet(with_lora=with_lora, nonzero_b=nonzero_b),
                config=SimpleNamespace(
                    video_temporal_causal=False,
                    teacher_forcing_kv_implementation="",
                    resolution="256",
                    input_caption_key="ai_caption",
                ),
                eval=lambda: None,
                _lora_overlay_summary=summary,
                device=torch.device("cpu"),
            )
            executor = SimpleNamespace(pipeline=pipe, device=torch.device("cpu"))
            return executor, SimpleNamespace()

        return _fake_load

    monkeypatch.setattr(
        "cosmos_framework.runtime.assembly.save_config",
        lambda config, out_dir: None,
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.assembly.project_inference_config",
        lambda config: _snapshot(tmp_path).config,
    )

    # Missing summary -> RuntimeError
    monkeypatch.setattr(
        mot_checkpoint, "load_model_from_checkpoint", _make_fake_loader(summary=None, with_lora=True, nonzero_b=True)
    )
    with pytest.raises(RuntimeError, match="_lora_overlay_summary is missing"):
        runner._training_inferencer(setup)

    # Zero lora_B after setup -> RuntimeError
    valid_summary = LoRAOverlaySummary(
        checkpoint_path="/tmp/lora",
        model_path="/tmp/lora/model",
        weights_source_requested="auto",
        weights_source="net",
        lora_keys_loaded=2,
        extra_keys_loaded=0,
        lora_module_count=1,
        lora_b_l2_norm=0.5,
        metadata_verified=True,
        load_seconds=0.01,
    )
    monkeypatch.setattr(
        mot_checkpoint,
        "load_model_from_checkpoint",
        _make_fake_loader(summary=valid_summary, with_lora=True, nonzero_b=False),
    )
    with pytest.raises(RuntimeError, match="zero lora_B L2 norm"):
        runner._training_inferencer(setup)

    # Valid nonzero LoRA -> succeeds and forwards LoRAOverlayConfig
    captured_overlay.clear()
    monkeypatch.setattr(
        mot_checkpoint,
        "load_model_from_checkpoint",
        _make_fake_loader(summary=valid_summary, with_lora=True, nonzero_b=True),
    )
    owner = runner._training_inferencer(setup)
    assert captured_overlay == [LoRAOverlayConfig(checkpoint_path="/tmp/lora")]
    assert owner.executor is not None
    assert owner.executor.pipeline._lora_overlay_summary == valid_summary


@pytest.mark.L0
@pytest.mark.CPU
def test_flat_export_fingerprint_changes_when_the_export_at_a_path_changes(tmp_path: Path) -> None:
    """The flat-to-Diffusers conversion cache is keyed by the export's content as well as its path, so a later
    iteration exported over the same directory is converted again instead of reusing the earlier tensors."""
    export = tmp_path / "model"
    export.mkdir()
    (export / "model.safetensors").write_bytes(b"\x00" * 16)
    (export / "checkpoint.json").write_text('{"iteration": 5}')
    first = runner._flat_export_fingerprint(export)
    assert first == runner._flat_export_fingerprint(export)
    (export / "checkpoint.json").write_text('{"iteration": 6}')
    assert runner._flat_export_fingerprint(export) != first


@pytest.mark.L0
@pytest.mark.CPU
def test_run_metadata_comes_from_the_resolved_snapshot() -> None:
    """A cold run has no loaded executor; the Auto caption task is read from the snapshot the run resolved."""
    cold = SimpleNamespace(config={"per_view_caption_task": "av_multiview_transfer"})
    loaded = SimpleNamespace(snapshot=SimpleNamespace(config={"per_view_caption_task": "other"}))
    assert inferencer._snapshot_config_for_run(None, cold, None) == {"per_view_caption_task": "av_multiview_transfer"}
    assert inferencer._snapshot_config_for_run(loaded, None, None) == {"per_view_caption_task": "other"}
    assert inferencer._snapshot_config_for_run(SimpleNamespace(snapshot=None), None, "fallback") == "fallback"


def test_create_inferencer_forwards_http_dcp_and_experiment_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from cosmos_framework.inference import runner as runner_mod
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides

    captured: dict[str, object] = {}

    def fake_training_inferencer(setup: object, *, experiment_module: str | None = None) -> object:
        captured["setup"] = setup
        captured["experiment_module"] = experiment_module
        return SimpleNamespace(parallelism_preset=None)

    from cosmos_framework.inference.preprocessing import omni_requests as omni_req_mod
    from cosmos_framework.parallelism import context as parallelism_ctx

    monkeypatch.setattr(parallelism_ctx, "_maybe_init_distributed", lambda: None)
    monkeypatch.setattr(runner_mod, "training_inferencer", fake_training_inferencer)
    monkeypatch.setattr(omni_req_mod, "_get_device_memory_bytes", lambda: 80 * 1024**3)

    setup = OmniSetupOverrides(
        checkpoint_path="http://127.0.0.1:8081/checkpoint/model",
        config_file="cosmos_framework/configs/base/config.py",
        experiment="vision_sft_nano",
        output_dir=tmp_path,
    )
    mod = "cosmos_framework.configs.base.config"
    runner_mod.create_inferencer(setup, experiment_module=mod)

    assert captured["experiment_module"] == mod
    assert getattr(captured["setup"], "checkpoint_path") == "http://127.0.0.1:8081/checkpoint/model"


def test_duplicate_request_names_fail_before_writing(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    records = tmp_path / "inputs.jsonl"
    records.write_text(
        "".join(
            json.dumps({"name": "sample", "prompt": p, "num_frames": 1, "seed": seed}) + "\n"
            for p, seed in [("A red cube.", 17), ("A blue ball.", 25)]
        )
    )
    with pytest.raises(ValueError, match="Duplicate name"):
        runner.run_inference([records], tmp_path / "out", pipeline=pipeline)
    assert not pipeline.calls
    assert not (tmp_path / "out/sample/vision.jpg").exists()


def test_resume_verified_samples_without_rewriting_results(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    out = tmp_path / "out"
    request = _request(tmp_path, seed=9)
    first = runner.run_inference([request], out, pipeline=pipeline)
    receipt = out / "sample/sample_outputs.json"
    before = receipt.stat().st_mtime_ns
    again = runner.run_inference([request], out, pipeline=pipeline, resume=True)
    assert again == first
    assert len(pipeline.calls) == 1
    assert receipt.stat().st_mtime_ns == before
    old = receipt.read_bytes()
    with pytest.raises(ValueError, match="different request"):
        runner.run_inference([_request(tmp_path, seed=10)], out, pipeline=pipeline, resume=True)
    with pytest.raises(ValueError, match="different request"):
        runner.run_inference([request], out, pipeline=pipeline, resume=True, quantization_fp8_granularity="per_tensor")
    assert receipt.read_bytes() == old and len(pipeline.calls) == 1


def test_resume_retries_interrupted_video_overwrite(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    av = pytest.importorskip("av")
    request = _request(tmp_path, seed=9, num_frames=5, num_outputs=2)
    out = tmp_path / "out"
    first = runner.run_inference([request], out, pipeline=pipeline)
    video = out / "sample/0/vision.mp4"
    prefix = video.read_bytes()[:16]
    untouched = _output_inventory(out / "sample/1")

    def interrupt(frames: Any, handle: Any, **kwargs: Any) -> None:
        handle.write(prefix)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(media, "_write_video", interrupt)
        with pytest.raises(KeyboardInterrupt):
            runner.run_inference([request], out, pipeline=pipeline)
    assert video.read_bytes() == prefix
    repaired = runner.run_inference([request], out, pipeline=pipeline, resume=True)
    assert repaired == first
    assert [call["seed"] for call in pipeline.calls] == [[9], [10], [9], [9]]
    assert _output_inventory(out / "sample/1") == untouched
    with av.open(str(video)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 5


def _image_downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from cosmos_framework.inference.preprocessing import requests

    downloads: list[str] = []

    def download(url: str, path: Path) -> None:
        downloads.append(url)
        Image.new("RGB", (8, 6), Path(url).stem).save(path)

    monkeypatch.setattr(requests, "_download_file_url", download)
    return downloads


def _output_inventory(out: Path) -> dict:
    return {
        p.relative_to(out): (p.resolve(), p.read_bytes(), p.stat().st_mtime_ns) for p in out.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("same_batch", [False, True])
@pytest.mark.parametrize("input_first", [False, True])
def test_url_inputs_and_generated_artifacts_must_not_alias(
    tmp_path: Path,
    multimodal: RecordingPipeline,
    monkeypatch: pytest.MonkeyPatch,
    alias: bool,
    same_batch: bool,
    input_first: bool,
) -> None:
    _image_downloads(monkeypatch)
    out = tmp_path / "out"
    cache = out / "scene/inputs"
    if alias:
        cache.mkdir(parents=True)
        (out / "scene-alias").symlink_to(cache, target_is_directory=True)
    image = {"name": "scene-alias" if alias else "scene/inputs", "prompt": "A red cube.", "num_frames": 1, "seed": 7}
    reasoner = {
        "name": "scene",
        "model_mode": "reasoner",
        "prompt": "Describe.",
        "vision_path": "https://example.org/red.jpg",
    }
    first, second = (reasoner, image) if input_first else (image, reasoner)

    def run(*requests: dict[str, Any], resume: bool = False) -> list:
        return runner.run_inference([_requests(tmp_path, *requests)], out, pipeline=multimodal, resume=resume)

    original = [] if same_batch else run(first)
    if not same_batch:
        assert original[0].status == "success"
        with Image.open(cache / "vision.jpg") as picture:
            assert picture.size == ((8, 6) if input_first else (256, 256))
    before = _output_inventory(out)
    calls = (len(multimodal.calls), len(multimodal.net.calls))
    with pytest.raises(ValueError, match="vision.jpg"):
        if same_batch:
            run(first, second)
        else:
            run(second)
    assert _output_inventory(out) == before
    assert not list(out.glob(".pending-*"))
    if not same_batch:
        assert run(first, resume=True) == original
        assert _output_inventory(out) == before
    assert (len(multimodal.calls), len(multimodal.net.calls)) == calls


def test_url_inputs_allow_nonconflicting_nested_outputs(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads = _image_downloads(monkeypatch)
    out = tmp_path / "out"
    url = "https://example.org/red.png"
    path = _requests(
        tmp_path,
        {"name": "scene/inputs", "prompt": "A red cube.", "num_frames": 1, "seed": 7},
        {"name": "scene", "model_mode": "reasoner", "prompt": "Describe.", "vision_path": url},
    )
    results = runner.run_inference([path], out, pipeline=multimodal)
    assert len(results) == 2 and all(result.status == "success" for result in results)
    before = _output_inventory(out)
    assert {Path("scene/inputs/vision.jpg"), Path("scene/inputs/vision.png")} <= before.keys()
    assert runner.run_inference([path], out, pipeline=multimodal, resume=True) == results
    assert _output_inventory(out) == before
    assert downloads == [url] and len(multimodal.calls) == len(multimodal.net.calls) == 1


@pytest.mark.parametrize("alias", ["missing-metadata", "symlink", "hardlink"])
def test_url_inputs_protect_indexed_cache(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    _image_downloads(monkeypatch)
    out = tmp_path / "out"
    base = _request(
        tmp_path, name="scene", model_mode="reasoner", vision_path="https://example.org/red.jpg", num_outputs=2
    )
    results = runner.run_inference([base], out, pipeline=multimodal)
    cached = out / "scene/inputs/vision.jpg"
    name = "scene/inputs" if alias == "missing-metadata" else "linked"
    if alias == "missing-metadata":
        # Index 1 still references its input even if the metadata and index 0 receipt have gone.
        (out / "scene/inputs/vision.jpg.meta").unlink()
        (out / "scene/0/sample_outputs.json").unlink()
    else:
        link = out / name / "vision.jpg"
        link.parent.mkdir()
        if alias == "symlink":
            link.symlink_to(cached)
        else:
            link.hardlink_to(cached)
    before = _output_inventory(out)
    image = _requests(tmp_path, {"name": name, "prompt": "A red cube.", "num_frames": 1})
    with pytest.raises(ValueError, match="vision.jpg"):
        runner.run_inference([image], out, pipeline=multimodal)
    assert _output_inventory(out) == before and not list(out.glob(".pending-*"))
    assert len(results) == len(multimodal.net.calls) == 2 and not multimodal.calls


@pytest.mark.parametrize(
    ("mode", "frames", "extension"),
    [("image2image", 17, "mp4"), ("image2image", 1, "mp4"), ("image2image", 17, "png"), ("text2video", 17, "jpg")],
)
def test_url_inputs_protect_variable_length_transfer(
    tmp_path: Path, pipeline: RecordingPipeline, mode: str, frames: int, extension: str
) -> None:
    from cosmos_framework.inference.preprocessing.control_media_test import write_ffv1_video

    out = tmp_path / "out"
    cache = out / "scene/inputs"
    cache.mkdir(parents=True)
    media = cache / f"vision.{extension}"
    media.write_bytes(b"cached input")
    Path(f"{media}.meta").write_text(json.dumps({"url": f"https://example.org/source.{extension}"}))
    source = tmp_path / "source.png"
    Image.new("RGB", (48, 32), "red").save(source)
    control = source
    if extension == "mp4":
        control = tmp_path / "control.mkv"
        write_ffv1_video(control, np.zeros((5, 32, 48, 3), dtype=np.uint8), fps=12)
    request = _request(
        tmp_path,
        name="scene/inputs",
        num_frames=frames,
        resolution="256",
        model_mode=mode,
        vision_path=str(source) if mode == "image2image" else None,
        depth={"control_path": str(control)},
    )
    before = _output_inventory(out)
    with pytest.raises(ValueError, match=media.name):
        runner.run_inference([request], out, pipeline=pipeline)
    assert not pipeline.calls and _output_inventory(out) == before


def test_staged_url_uses_process_group_writer(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads = _image_downloads(monkeypatch)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    request = _request(tmp_path, model_mode="reasoner", vision_path="https://example.org/red.png")
    view = inferencer._request_view(pipeline.snapshot, None)
    staging = tmp_path / "out/.pending"
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    inferencer._prepare_requests([request], tmp_path / "out", view, None, staging=staging)
    assert not downloads and not staging.exists()
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    inferencer._prepare_requests([request], tmp_path / "out", view, None, staging=staging)
    assert downloads == ["https://example.org/red.png"]
    assert (staging / "sample/inputs/vision.png").is_file()


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_relative_url_resume_uses_absolute_paths(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, num_outputs: int
) -> None:
    downloads = _image_downloads(monkeypatch)
    monkeypatch.chdir(tmp_path)
    url = "https://example.org/red.png"
    request = _request(tmp_path, model_mode="reasoner", vision_path=url, num_outputs=num_outputs)
    cli = tyro.cli(runner.InferenceArgs, args=["-i", str(request), "-o", "relative"])
    first = runner.run_inference(cli.input, cli.output, pipeline=multimodal)
    before = _output_inventory(cli.output)
    assert runner.run_inference(cli.input, cli.output, pipeline=multimodal, resume=True) == first
    assert runner.run_inference(cli.input, cli.output.resolve(), pipeline=multimodal, resume=True) == first
    assert all(result.args["vision_path"] == str(tmp_path / "relative/sample/inputs/vision.png") for result in first)
    assert downloads == [url] and len(multimodal.net.calls) == num_outputs
    assert _output_inventory(cli.output) == before


@pytest.mark.parametrize(
    ("original", "retry", "invalid"),
    [(2, 2, True), (2, 1, True), (1, 2, False), (2, 1, False), (3, 2, False)],
)
def test_url_resume_protects_shared_inputs(
    tmp_path: Path,
    multimodal: RecordingPipeline,
    monkeypatch: pytest.MonkeyPatch,
    original: int,
    retry: int,
    invalid: bool,
) -> None:
    downloads = _image_downloads(monkeypatch)
    out = tmp_path / "out"
    red, blue = "https://example.org/red.png", "https://example.org/blue.png"
    first = _request(tmp_path, model_mode="reasoner", vision_path=red, num_outputs=original)
    results = runner.run_inference([first], out, pipeline=multimodal)
    assert len(results) == original and all(result.status == "success" for result in results)
    if original == 3:
        # Even if earlier receipts disappeared, the surviving index still owns the shared input.
        for index in range(2):
            (out / "sample" / str(index) / "sample_outputs.json").unlink()
    before = _output_inventory(out)
    mode = "audio_image2video" if invalid else "reasoner"
    changed = _request(tmp_path, model_mode=mode, vision_path=blue, num_outputs=retry)
    with pytest.raises(ValueError) as error:
        runner.run_inference([changed], out, pipeline=multimodal, skip_invalid_samples=True)
    assert downloads == [red, blue]
    assert _output_inventory(out) == before
    assert "successful" in str(error.value)
    assert not list(out.glob(".pending-*"))
    assert len(multimodal.net.calls) == original


@pytest.mark.parametrize("mixed", [False, True])
def test_skip_publishes_only_accepted_inputs(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    downloads = _image_downloads(monkeypatch)
    out = tmp_path / "out"
    invalid = {"name": "group/skip", "model_mode": "audio_image2video", "vision_path": "https://example.org/blue.png"}
    valid = {
        "name": "group/ok",
        "prompt": "Describe.",
        "model_mode": "reasoner",
        "vision_path": "https://example.org/red.png",
        "num_outputs": 2,
    }
    path = _requests(tmp_path, invalid, valid) if mixed else _requests(tmp_path, invalid)
    if mixed:
        results = runner.run_inference([path], out, pipeline=multimodal, skip_invalid_samples=True)
        assert [r.status for r in results] == ["skip", "success", "success"]
        assert (out / "group/ok/inputs/vision.png.meta").is_file()
        assert (out / "group/ok/inputs/vision.png").is_file()
    else:
        with pytest.raises(ValueError, match="All 1 inference samples were skipped"):
            runner.run_inference([path], out, pipeline=multimodal, skip_invalid_samples=True)
    assert invalid["vision_path"] in downloads
    skipped = out / "group/skip"
    assert "requires a sound_path" in _receipt(skipped)["message"]
    assert list(skipped.iterdir()) == [skipped / "sample_outputs.json"]
    assert not list(out.glob(".pending-*"))


@pytest.mark.parametrize("change", ["setup", "url"])
def test_rejected_resume_keeps_original_inputs_and_setup(
    tmp_path: Path, multimodal: RecordingPipeline, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    downloads = _image_downloads(monkeypatch)
    out = tmp_path / "out"

    def run(color: str, **options: Any) -> list:
        request = _request(
            tmp_path, model_mode="reasoner", prompt="Describe.", vision_path=f"https://example.org/{color}.png"
        )
        return runner.run_inference([request], out, pipeline=multimodal, resume=True, **options)

    first = run("red")
    before = _output_inventory(out)
    assert Path("sample/inputs/vision.png.meta") in before
    with pytest.raises(ValueError, match="different request"):
        if change == "setup":
            run("red", quantization_fp8_granularity="per_tensor")
        else:
            run("blue")
    assert _output_inventory(out) == before
    assert run("red") == first
    assert downloads.count("https://example.org/red.png") == 1
    assert len(multimodal.net.calls) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_skipped_and_expanded_destinations_are_checked_together(
    tmp_path: Path, pipeline: RecordingPipeline, reverse: bool
) -> None:
    records = tmp_path / "requests.jsonl"
    rows = [
        {"name": "cube", "prompt": "A cube", "num_frames": 1, "num_outputs": 2},
        {"name": "cube/0", "prompt": "Invalid", "num_frames": 1, "enable_sound": True},
    ]
    if reverse:
        rows.reverse()
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "out"
    for _ in range(2):
        with pytest.raises(ValueError, match="Duplicate inference output directory"):
            runner.run_inference([records], out, pipeline=pipeline, skip_invalid_samples=True)
        assert not pipeline.calls
        assert not list(out.rglob("*"))


def test_resume_rejects_changed_image_at_same_path(tmp_path: Path, multimodal: RecordingPipeline) -> None:
    image = tmp_path / "cube.png"
    Image.new("RGB", (8, 6), "red").save(image, compress_level=0)
    request = _request(tmp_path, model_mode="reasoner", prompt="Describe.", vision_path=image.name)
    out = tmp_path / "out"
    first = runner.run_inference([request], out, pipeline=multimodal)
    assert first[0].status == "success"
    before = (out / "sample/sample_outputs.json").read_bytes()
    assert runner.run_inference([request], out, pipeline=multimodal, resume=True) == first
    original = image.stat()
    Image.new("RGB", (8, 6), "blue").save(image, compress_level=0)
    os.utime(image, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert image.stat().st_size == original.st_size
    with pytest.raises(ValueError, match="different request"):
        runner.run_inference([request], out, pipeline=multimodal, resume=True)
    assert len(multimodal.net.calls) == 1
    assert (out / "sample/sample_outputs.json").read_bytes() == before


def test_resume_tracks_nested_inputs_and_audio(tmp_path: Path) -> None:
    audio = tmp_path / "sound.wav"
    control = tmp_path / "control.mp4"
    audio.write_bytes(b"tone")
    control.write_bytes(b"clip")
    inputs = {"sound_path": audio, "controls": [{"control_path": str(control)}], "prompt": str(tmp_path)}
    assert set(inferencer._input_files(inputs)) == {audio, control}
    first = inferencer._input_digest(audio)
    audio.write_bytes(b"beat")
    assert inferencer._input_digest(audio) != first


@pytest.mark.parametrize(
    "component", ["transformer/model.safetensors", "lidar_vae/config.json", "lidar_vae/model.safetensors"]
)
def test_resume_rejects_replaced_local_shard(tmp_path: Path, pipeline: RecordingPipeline, component: str) -> None:
    shard = pipeline.snapshot.path / component
    shard.parent.mkdir()
    shard.write_bytes(b"first")
    out = tmp_path / "out"
    request = _request(tmp_path, seed=5)
    first = runner.run_inference([request], out, pipeline=pipeline)
    assert runner.run_inference([request], out, pipeline=pipeline, resume=True) == first
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"other")
    replacement.replace(shard)
    with pytest.raises(ValueError, match="different request"):
        runner.run_inference([request], out, pipeline=pipeline, resume=True)
    assert len(pipeline.calls) == 1


def test_resume_missing_artifacts_and_retry_errors(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    out = tmp_path / "out"
    request = _request(tmp_path, seed=9, num_outputs=2)
    runner.run_inference([request], out, pipeline=pipeline)
    (out / "sample/1/vision.jpg").unlink()
    again = runner.run_inference([request], out, pipeline=pipeline, resume=True)
    assert [call["seed"] for call in pipeline.calls] == [[9], [10], [10]]
    assert [r.args["seed"] for r in again] == [9, 10]
    receipt = out / "sample/0/sample_outputs.json"
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), status="error")))
    runner.run_inference([request], out, pipeline=pipeline, resume=True)
    assert [call["seed"] for call in pipeline.calls] == [[9], [10], [10], [9]]


def test_resume_preserves_batch_boundaries() -> None:
    first, second, video = [SimpleNamespace(output_dir=Path(name)) for name in ("a", "b", "video")]
    assert inferencer._resume_batches([[first, second], [video]], {first.output_dir}) == [[second], [video]]


def test_resume_rejects_inconsistent_rank_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inferencer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(inferencer.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(inferencer.dist, "all_reduce", lambda counts, op: counts.add_(torch.tensor([1, 0])))
    inferencer._check_resume_mask([True, False], "cpu")
    with pytest.raises(ValueError, match="Ranks disagree"):
        inferencer._check_resume_mask([False, True], "cpu")


def test_skipped_request_cannot_replace_success(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    out = tmp_path / "out"
    runner.run_inference([_request(tmp_path, seed=9)], out, pipeline=pipeline)
    receipt = out / "sample/sample_outputs.json"
    before = receipt.read_bytes()
    with pytest.raises(ValueError, match="successful"):
        inferencer._skip_receipt(
            SimpleNamespace(output_dir=receipt.parent, name="sample"), {"name": "sample"}, ValueError("invalid"), True
        )
    assert receipt.read_bytes() == before
