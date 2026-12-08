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

"""The action modes (``forward_dynamics`` / ``inverse_dynamics`` / ``wam``) on the standalone route (RF-032-3 slice C).

A ``RecordingPipeline`` stand-in that returns the anchored dict shape for action batches pins, per mode, what the
runner hands the executor (the legacy ``get_action_sample_data`` dict under ``action``, the cropped content geometry,
the formatter's dict caption, no conditioning tensor / indexes / negative prompt), what it writes (``vision.mp4`` for
every mode, ``content.action`` for the generated-action modes only, the ``--debug`` ``sample_data.*`` /
``output.*`` key sets of the legacy dumps) and the request admission (the request layer's default conditioning is
accepted and user indexes refused; action fields on a vision mode keep today's refusal).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.action.utils.action_processing import ActionProcessingRecord
from cosmos_framework.datasets.generator.action.utils.domain_utils import (
    EMBODIMENT_TO_DOMAIN_ID,
    EMBODIMENT_TO_RAW_ACTION_DIM,
)
from cosmos_framework.inference import runner
from cosmos_framework.inference.loading.mot import DiffusersSnapshot
from cosmos_framework.inference.preprocessing import batching
from cosmos_framework.inference.preprocessing.action import (
    ACTION_REQUEST_FIELDS,
    action_request_conditioning,
)
from cosmos_framework.inference.preprocessing.omni_requests import ConditionVisionMode, ModelMode
from cosmos_framework.inference.runner_test import RecordingPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CLIP_FRAMES, CLIP_H, CLIP_W, FPS = 8, 48, 64, 4
CHUNK = 4
DOMAIN, DOMAIN_ID, RAW_DIM = "bridge_orig_lerobot", 7, 10
# 48x64 snaps to the "4,3" entry of the "256" table (W, H) = (320, 256): the content stays 48x64 at the top-left.
PAD_H, PAD_W = 256, 320
MODES = (ModelMode.FORWARD_DYNAMICS, ModelMode.INVERSE_DYNAMICS, ModelMode.WAM)
GENERATED = (ModelMode.INVERSE_DYNAMICS, ModelMode.WAM)
OMIT = object()  # `_request(..., field=OMIT)` leaves the field out of the request body


def _synthetic_pixels(num_frames: int) -> np.ndarray:  # [T,H,W,3] uint8
    t = np.arange(num_frames, dtype=np.int64)[:, None, None, None]
    y = np.arange(CLIP_H, dtype=np.int64)[None, :, None, None]
    x = np.arange(CLIP_W, dtype=np.int64)[None, None, :, None]
    c = np.arange(3, dtype=np.int64)[None, None, None, :]
    return ((t * 29 + y * 3 + x * 2 + c * 60) % 256).astype(np.uint8)


@pytest.fixture(scope="module")
def media_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torchvision_io = pytest.importorskip("torchvision.io")
    pil_image = pytest.importorskip("PIL.Image")
    root = tmp_path_factory.mktemp("action_media")
    pixels = _synthetic_pixels(CLIP_FRAMES)
    torchvision_io.write_video(str(root / "clip.mp4"), torch.from_numpy(pixels), fps=FPS)
    pil_image.fromarray(pixels[0]).save(root / "frame.png")
    rows = [[float(step * RAW_DIM + col) / 10.0 for col in range(RAW_DIM)] for step in range(CHUNK)]
    (root / "actions.json").write_text(json.dumps(rows))
    return root


class ActionRecordingPipeline(RecordingPipeline):
    """``RecordingPipeline`` whose ``generate`` returns the anchored dict shape for an action batch.

    The executor returns ``{"vision": [...]}`` for a forward-dynamics batch and adds ``"action"`` (one
    ``[T, D_raw]`` tensor per sample) when the actions were denoised; the stand-in returns a recognizable ramp.
    """

    def generate(self, captions: list[Any], **kwargs: Any) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
        self.calls.append({"prompts": captions, **kwargs})
        vision = [
            torch.zeros(1, 3, kwargs["num_frames"], kwargs["height"], kwargs["width"], dtype=self.dtype)
            for _ in captions
        ]
        batches = kwargs.get("action")
        if not batches:
            return vision
        if all(mode == "forward_dynamics" for batch in batches for mode in batch["mode"]):
            return {"vision": vision}
        actions = []
        for batch in batches:
            steps, raw = int(batch["action"][0][0].shape[0]), int(batch["raw_action_dim"][0])
            actions.append(torch.arange(steps * raw, dtype=torch.float32).reshape(steps, raw) / 10.0)  # [T,D_raw]
        return {"vision": vision, "action": actions}


def _snapshot(root: Path) -> DiffusersSnapshot:
    """The runner_test artifact settings plus what the action route reads of the published model config."""
    return DiffusersSnapshot(
        root,
        {
            "model": {
                "config": {
                    "resolution": "256",
                    "input_caption_key": "ai_caption",
                    "input_video_key": "video",
                    "action_gen": True,
                    "max_action_dim": 64,
                    "parallelism": {"precision": "bfloat16"},
                    "tokenizer": {"temporal_compression_factor": 4, "spatial_compression_factor": 16},
                    "vlm_config": {"model_name": "nvidia/Cosmos3-Nano-Reasoner", "use_system_prompt": False},
                    "video_temporal_causal": False,
                }
            }
        },
        {"dtype": "bfloat16"},
        {},
        {},
    )


@pytest.fixture
def pipeline(tmp_path: Path) -> ActionRecordingPipeline:
    return ActionRecordingPipeline(_snapshot(tmp_path))


def _request(tmp_path: Path, media_dir: Path, mode: ModelMode, **fields: Any) -> Path:
    body: dict[str, Any] = {
        "name": "sample",
        "model_mode": mode.value,
        "prompt": "Pick up the cup",
        "vision_path": str(media_dir / "clip.mp4"),
        "domain_name": DOMAIN,
        "num_frames": CHUNK + 1,
        "resolution": "256",
        "fps": FPS,
        "seed": 3,
    }
    if mode == ModelMode.FORWARD_DYNAMICS:
        body["action_path"] = str(media_dir / "actions.json")
    for key, value in fields.items():
        if value is OMIT:
            body.pop(key, None)
        else:
            body[key] = value
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(body))
    return path


def _expected_plan(mode: ModelMode) -> SequencePlan:
    """``build_sequence_plan_from_mode`` per mode at chunk 4 (the recon table of RF-032-3)."""
    vision = list(range((CHUNK + 1 - 1) // 4 + 1)) if mode == ModelMode.INVERSE_DYNAMICS else [0]
    action = list(range(CHUNK)) if mode == ModelMode.FORWARD_DYNAMICS else []
    return SequencePlan(
        has_text=True,
        has_vision=True,
        has_action=True,
        condition_frame_indexes_vision=vision,
        condition_frame_indexes_action=action,
        action_start_frame_offset=1,
    )


@pytest.mark.parametrize("mode", MODES)
def test_action_request_hands_the_legacy_batch_to_the_executor(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline, mode: ModelMode
) -> None:
    results = runner.run_inference([_request(tmp_path, media_dir, mode)], tmp_path / "out", pipeline=pipeline)
    assert [result.status for result in results] == ["success"]
    (call,) = pipeline.calls
    # Geometry: the cropped content size and chunk + 1 frames; no conditioning tensor, indexes or negative prompt.
    assert (call["height"], call["width"], call["num_frames"], call["fps"]) == (CLIP_H, CLIP_W, CHUNK + 1, FPS)
    assert call["conditioning_images"] == [None] and "condition_frame_indexes_vision" not in call
    assert call["negative_prompts"] is None and call["seed"] == [3]
    assert (call["num_steps"], call["guidance"], call["shift"]) == (30, 1.0, 10.0)  # the mode defaults
    # The caption handed to the model is the training JSON string of the formatter's dict (D7 + the declared
    # legacy-defect deviation: the chat templates render a dict user turn empty), not a templated string.
    (caption_text,) = call["prompts"]
    assert isinstance(caption_text, str)
    prompt = json.loads(caption_text)
    assert caption_text == json.dumps(prompt)
    assert prompt["actions"][0]["description"] == "Pick up the cup."
    assert prompt["resolution"] == {"H": PAD_H, "W": PAD_W} and prompt["fps"] == float(FPS)
    assert "cinematography" not in prompt  # view_point None drops the framing (D7)
    # The legacy get_action_sample_data dict, one per prompt, batch size 1.
    (batch,) = call["action"]
    assert set(batch) == {
        "video",
        "action",
        "raw_action_dim",
        "action_processing_record",
        "mode",
        "ai_caption",
        "prompt",
        "conditioning_fps",
        "image_size",
        "domain_id",
        "sequence_plan",
    }
    assert (
        batch["mode"] == [mode.value]
        and batch["prompt"] == ["Pick up the cup"]
        and batch["ai_caption"] == [caption_text]
    )
    assert (
        tuple(batch["video"][0][0].shape) == (3, CHUNK + 1, PAD_H, PAD_W) and batch["video"][0][0].dtype == torch.uint8
    )
    assert batch["image_size"].tolist() == [[PAD_H, PAD_W, CLIP_H, CLIP_W]]
    assert int(batch["domain_id"][0]) == DOMAIN_ID and int(batch["raw_action_dim"][0]) == RAW_DIM
    assert batch["action_processing_record"] == [ActionProcessingRecord(raw_action_dim=RAW_DIM, action_normalizer=None)]
    assert batch["sequence_plan"] == [_expected_plan(mode)]
    action = batch["action"][0][0]
    assert tuple(action.shape) == (CHUNK, 64) and action.dtype == torch.float32
    if mode == ModelMode.FORWARD_DYNAMICS:
        rows = json.loads((media_dir / "actions.json").read_text())
        assert torch.equal(action[:, :RAW_DIM], torch.tensor(rows)) and not action[:, RAW_DIM:].any()
    else:
        assert not action.any()


@pytest.mark.parametrize("mode", MODES)
def test_action_outputs_write_vision_and_content_action_for_generated_actions(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline, mode: ModelMode
) -> None:
    (result,) = runner.run_inference([_request(tmp_path, media_dir, mode)], tmp_path / "out", pipeline=pipeline)
    sample_dir = tmp_path / "out" / "sample"
    assert result.outputs[0].files == [sample_dir / "vision.mp4"]
    receipt = json.loads((sample_dir / "sample_outputs.json").read_text())
    content = receipt["outputs"][0]["content"]
    assert receipt["args"]["condition_frame_indexes_vision"] == [0, 1]  # the request layer's video default (D4)
    if mode in GENERATED:
        expected = (torch.arange(CHUNK * RAW_DIM, dtype=torch.float32).reshape(CHUNK, RAW_DIM) / 10.0).tolist()
        assert content == {"action": expected}
    else:
        assert content == {}
    assert sorted(path.name for path in sample_dir.iterdir()) == [
        "sample_args.json",
        "sample_outputs.json",
        "vision.mp4",
    ]


@pytest.mark.parametrize("mode", MODES)
def test_debug_dumps_the_legacy_action_batch_and_output(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline, mode: ModelMode
) -> None:
    (result,) = runner.run_inference(
        [_request(tmp_path, media_dir, mode)], tmp_path / "out", pipeline=pipeline, debug=True
    )
    sample_dir = tmp_path / "out" / "sample"
    assert [Path(path).name for path in result.outputs[0].files] == ["output.safetensors", "vision.mp4"]
    tensors = load_file(str(sample_dir / "sample_data.safetensors"))
    with (sample_dir / "sample_data.pickle").open("rb") as handle:
        pickled = pickle.load(handle)
    # save_data's split of the get_action_sample_data dict (the record is dropped by save_data itself).
    assert set(tensors) == {"raw_action_dim[0]", "conditioning_fps[0]", "domain_id[0]", "image_size"}
    assert tensors["domain_id[0]"].item() == DOMAIN_ID and tensors["raw_action_dim[0]"].item() == RAW_DIM
    assert tensors["conditioning_fps[0]"].item() == FPS and tensors["image_size"].tolist() == [
        [PAD_H, PAD_W, CLIP_H, CLIP_W]
    ]
    assert set(pickled) == {"video", "action", "mode", "ai_caption", "prompt", "sequence_plan"}
    assert pickled["mode"] == [mode.value] and pickled["sequence_plan"] == [_expected_plan(mode)]
    assert isinstance(pickled["ai_caption"][0], str) and isinstance(json.loads(pickled["ai_caption"][0]), dict)
    assert tuple(pickled["video"][0][0].shape) == (
        3,
        CHUNK + 1,
        PAD_H,
        PAD_W,
    )
    output = load_file(str(sample_dir / "output.safetensors"))
    assert output["vision"].shape == (3, CHUNK + 1, CLIP_H, CLIP_W)
    if mode in GENERATED:
        assert set(output) == {"vision", "action"} and output["action"].shape == (CHUNK, RAW_DIM)
    else:
        assert set(output) == {"vision"}


def test_action_request_admission(tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline) -> None:
    # An image vision_path resolves the image default ([0]) and is accepted the same way.
    image_request = _request(tmp_path, media_dir, ModelMode.WAM, vision_path=str(media_dir / "frame.png"))
    (result,) = runner.run_inference([image_request], tmp_path / "out", pipeline=pipeline)
    assert result.status == "success" and result.args["condition_frame_indexes_vision"] == [0]
    assert tuple(pipeline.calls[0]["action"][0]["video"][0][0].shape) == (3, CHUNK + 1, PAD_H, PAD_W)
    # User-supplied indexes are refused (D4: the plan comes from the mode); the request layer's own default passes.
    with pytest.raises(ValueError, match=r"wam supports only its default conditioning \(\[0, 1\]\)"):
        runner.run_inference(
            [_request(tmp_path, media_dir, ModelMode.WAM, condition_frame_indexes_vision=[0])],
            tmp_path / "out2",
            pipeline=pipeline,
        )
    explicit_default = _request(tmp_path, media_dir, ModelMode.WAM, condition_frame_indexes_vision=[0, 1])
    assert runner.run_inference([explicit_default], tmp_path / "out3", pipeline=pipeline)[0].status == "success"
    # Action fields on a vision mode keep today's refusal, with the same message.
    with pytest.raises(ValueError, match="does not support active options: action_path"):
        runner.run_inference(
            [_request(tmp_path, media_dir, ModelMode.TEXT2VIDEO, action_path=str(media_dir / "actions.json"))],
            tmp_path / "out4",
            pipeline=pipeline,
        )
    with pytest.raises(ValueError, match="does not support active options: domain_name, view_point"):
        runner.run_inference(
            [_request(tmp_path, media_dir, ModelMode.TEXT2VIDEO, view_point="ego_view")],
            tmp_path / "out5",
            pipeline=pipeline,
        )
    # A model without action support is refused by the request layer before any model work.
    no_action = ActionRecordingPipeline(_snapshot(tmp_path))
    no_action.snapshot.config["model"]["config"]["action_gen"] = False
    with pytest.raises(ValueError, match="requires a model with action support"):
        runner.run_inference([_request(tmp_path, media_dir, ModelMode.WAM)], tmp_path / "out6", pipeline=no_action)


def test_view_point_adds_the_framing_and_forward_dynamics_needs_its_action_file(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    (result,) = runner.run_inference(
        [_request(tmp_path, media_dir, ModelMode.WAM, view_point="ego_view")], tmp_path / "out", pipeline=pipeline
    )
    assert result.status == "success"
    assert "framing" in json.loads(pipeline.calls[0]["prompts"][0])["cinematography"]
    # The legacy quirk (D7): forward dynamics with raw_action_dim only passes validation and asserts in _load_actions.
    with pytest.raises(ValueError, match="Error generating sample 'sample': action_path is required") as aborted:
        runner.run_inference(
            [_request(tmp_path, media_dir, ModelMode.FORWARD_DYNAMICS, action_path=None, raw_action_dim=RAW_DIM)],
            tmp_path / "out2",
            pipeline=pipeline,
        )
    assert isinstance(aborted.value.__cause__, AssertionError)


def test_action_samples_form_their_own_conditioning_family() -> None:
    def sample(mode: ModelMode, vision_path: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            model_mode=mode, editing_instruction=None, vision_path=vision_path, condition_frame_indexes_vision=[0, 1]
        )

    assert batching.conditioning_family(sample(ModelMode.WAM, "clip.mp4")) == "action"
    assert batching.conditioning_family(sample(ModelMode.FORWARD_DYNAMICS, None)) == "action"
    assert batching.conditioning_family(sample(ModelMode.TEXT2VIDEO, "clip.mp4")) == "conditioned"
    # RF-032-3 D5 revised (2026-10-30): format_prompt_as_json is honoured on the action arm, as legacy does
    assert ACTION_REQUEST_FIELDS == {
        "action_path",
        "domain_name",
        "raw_action_dim",
        "view_point",
        "format_prompt_as_json",
        # the public spellings of num_frames / resolution (inputs/omni/action_*.json, docs/inference.md "Action")
        "action_chunk_size",
        "image_size",
    }
    assert action_request_conditioning(ConditionVisionMode.VIDEO) == [0, 1]
    assert action_request_conditioning(ConditionVisionMode.IMAGE) == [0]
    assert action_request_conditioning(None) == []


@pytest.mark.parametrize(
    ("extra", "written_text"),
    [
        (
            {"golden_mse_max": 0.05, "nested": {"a": [1, 2], "b": None}},
            '"extra":{"golden_mse_max":0.05,"nested":{"a":[1,2],"b":null}}',
        ),
        (None, '"extra":{}'),
        ({}, '"extra":{}'),
    ],
    ids=["nested-dict", "none", "empty"],
)
def test_extra_request_metadata_passes_through_to_sample_args(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline, extra: dict | None, written_text: str
) -> None:
    # The original carried the free-form `extra` dict (common/args.py:885 `extra: Suppress[dict | None] = None`,
    # :923-924 None -> {}) into sample_args.json (`sample_args.model_dump_json()`, inference.py:3053) for every
    # mode and nothing on the generation path read it; the route admits it as the original did instead of
    # refusing it as an active option. Pinned for an action and a plain video request, with the written JSON
    # text (the same pydantic compact dump on both sides) for a nested dict, None and an empty dict.
    for mode, name in ((ModelMode.INVERSE_DYNAMICS, "id"), (ModelMode.TEXT2VIDEO, "t2v")):
        fields: dict[str, Any] = {"extra": extra, "name": name}
        if mode == ModelMode.TEXT2VIDEO:
            fields.update(vision_path=None, domain_name=None, raw_action_dim=None, prompt="A red cube.")
        else:
            fields["raw_action_dim"] = RAW_DIM
        request = _request(tmp_path, media_dir, mode, **fields)
        result = runner.run_inference([request], tmp_path / f"out-{name}", pipeline=pipeline)[0]
        assert result.status == "success", result.message
        text = (tmp_path / f"out-{name}" / name / "sample_args.json").read_text()
        assert written_text in text and json.loads(text)["extra"] == (extra or {})


def test_guided_action_requests_run_under_batched_cfg_through_run_inference(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # RF-033-2 C (D5 ruling): the pre-load refusal of REVIEW-15185 ruling B is lifted -- a guided action request under
    # effective batched CFG reaches the executor as the original runs it, with the fused (doubled) forward selected
    # by the batching option the route hands down (the fused call itself is pinned at the executor level:
    # trainer/pipelines/mot/generate_latents_action_test.py, generate_latents_pack_templates_test.py).
    for index, mode in enumerate((ModelMode.FORWARD_DYNAMICS, ModelMode.INVERSE_DYNAMICS, ModelMode.WAM)):
        (result,) = runner.run_inference(
            [_request(tmp_path, media_dir, mode, guidance=2.0)],
            tmp_path / f"out{index}",
            pipeline=pipeline,
            use_batched_cfg=True,
        )
        assert result.status == "success", result.message
        call = pipeline.calls[-1]
        assert call["guidance"] == 2.0 and call["use_batched_cfg"] is True, call
        assert call["action"][0]["mode"] == [mode.value]


# ---- Route-level validation nodes (user closing item ③, 2026-10-21): every error path of an action request driven from
# the request file through run_inference. Each node asserts the original's text verbatim (legacy main T, probed in the
# CI container: users/pzeren/rf030_action/validation_nodes/probes_round1.txt), that the executor is never asked for
# anything, and -- for the per-sample arm -- the error receipt in the original's form (common/inference.py:307,
# ``Error generating sample '<name>': <text>``). The raised form is asserted loosely on purpose (any exception whose str
# contains the text): today the shadow re-raises the validator's own exception where the original's ``generate()``
# wrapped it as ``ValueError("Error generating sample '<name>': <text>") from e`` (common/inference.py:304-308); the
# follow-up MR named in RF-032-3.md ("exception form at the run_inference boundary") moves the route to the original's
# form, and these nodes stand across that change.


def _receipt_message(output_dir: Path) -> str:
    (receipt,) = output_dir.rglob("sample_outputs.json")
    return json.loads(receipt.read_text())["message"]


def _run_rejected(
    tmp_path: Path,
    media_dir: Path,
    pipeline: ActionRecordingPipeline,
    mode: ModelMode,
    error: type[BaseException],
    text: str,
    **fields: Any,
) -> None:
    with pytest.raises(Exception) as info:  # noqa: B017 - the type is the follow-up MR's business (see above)
        runner.run_inference([_request(tmp_path, media_dir, mode, **fields)], tmp_path / "out", pipeline=pipeline)
    assert text in str(info.value)
    assert isinstance(info.value, error) or isinstance(info.value.__cause__, error)
    assert not pipeline.calls
    assert _receipt_message(tmp_path / "out") == f"Error generating sample 'sample': {text}"


def test_raw_action_dim_against_the_domain_table_is_refused_with_the_original_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # action.py:60-63 at T (_resolve_raw_action_dim), reached from the action arm of the sample loop.
    _run_rejected(
        tmp_path,
        media_dir,
        pipeline,
        ModelMode.WAM,
        ValueError,
        f"raw_action_dim (7) does not match domain_name={DOMAIN!r} dimension ({RAW_DIM})",
        raw_action_dim=7,
    )


@pytest.mark.parametrize("domain", ["libero", "hand_pose"])
def test_variable_width_domain_without_raw_action_dim_is_refused_with_the_original_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline, domain: str
) -> None:
    # action.py:53-56 at T; the fixed-width list is the table pinned against T below, so the text is the original's.
    assert domain in EMBODIMENT_TO_DOMAIN_ID and domain not in EMBODIMENT_TO_RAW_ACTION_DIM
    _run_rejected(
        tmp_path,
        media_dir,
        pipeline,
        ModelMode.INVERSE_DYNAMICS,
        ValueError,
        f"raw_action_dim is required for variable-width domain_name={domain!r}; "
        f"fixed-width domains: {sorted(EMBODIMENT_TO_RAW_ACTION_DIM)}",
        domain_name=domain,
    )


@pytest.mark.parametrize("domain_name", ["", None, OMIT], ids=["empty", "null", "absent"])
def test_an_empty_domain_name_is_refused_with_the_original_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline, domain_name: Any
) -> None:
    # The request layer turns a missing / null domain_name into "" (_build_action_data, args.py:1367-1368 at T) and
    # action.py:49 rejects it; the expected list is the table pinned against T below.
    _run_rejected(
        tmp_path,
        media_dir,
        pipeline,
        ModelMode.WAM,
        ValueError,
        f"invalid domain_name ''; expected one of {sorted(EMBODIMENT_TO_DOMAIN_ID)}",
        domain_name=domain_name,
    )


def test_embodiment_tables_follow_the_live_legacy_tree() -> None:
    # The two tables are re-copied from cosmos_framework/datasets/generator/action/utils/domain_utils.py at main T'
    # (last change f3348d35107, which gave webhumanaction_hand its fixed width 48; RF-032-3.md "tables follow T",
    # advanced to T' by RF-056 sync round 2): 35 domains, 31 fixed widths, four variable-width domains; the three
    # entries the stale copy had wrong, and the recorded domain unchanged (no re-record needed).
    assert len(EMBODIMENT_TO_DOMAIN_ID) == 35 and len(EMBODIMENT_TO_RAW_ACTION_DIM) == 31
    assert sorted(set(EMBODIMENT_TO_DOMAIN_ID) - set(EMBODIMENT_TO_RAW_ACTION_DIM)) == [
        "hand_pose",
        "libero",
        "no_action",
        "robocasa",
    ]
    assert (EMBODIMENT_TO_DOMAIN_ID["embodiment_b_20260828"], EMBODIMENT_TO_RAW_ACTION_DIM["embodiment_b_20260828"]) == (32, 50)
    assert EMBODIMENT_TO_DOMAIN_ID["webhumanaction_hand"] == 31
    assert EMBODIMENT_TO_RAW_ACTION_DIM["webhumanaction_hand"] == 48
    assert EMBODIMENT_TO_RAW_ACTION_DIM["webhumanaction_body"] == 57
    assert (EMBODIMENT_TO_DOMAIN_ID[DOMAIN], EMBODIMENT_TO_RAW_ACTION_DIM[DOMAIN]) == (DOMAIN_ID, RAW_DIM)


def test_a_domain_added_at_main_t_is_accepted_and_the_recorded_domain_is_unchanged(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # Before the re-copy the shadow refused embodiment_b_20260828 as an invalid domain_name while the original accepted it.
    (added,) = runner.run_inference(
        [_request(tmp_path, media_dir, ModelMode.WAM, domain_name="embodiment_b_20260828")],
        tmp_path / "out",
        pipeline=pipeline,
    )
    (bridge,) = runner.run_inference(
        [_request(tmp_path, media_dir, ModelMode.WAM)], tmp_path / "out2", pipeline=pipeline
    )
    assert added.status == "success" and bridge.status == "success"
    added_batch, bridge_batch = pipeline.calls[0]["action"][0], pipeline.calls[1]["action"][0]
    assert (int(added_batch["domain_id"][0]), int(added_batch["raw_action_dim"][0])) == (32, 50)
    assert (int(bridge_batch["domain_id"][0]), int(bridge_batch["raw_action_dim"][0])) == (DOMAIN_ID, RAW_DIM)


def test_a_request_without_resolution_takes_the_model_default_like_the_original(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # "'resolution' is required for action-conditioned inference." (inference.py:2150 at T) is unreachable from a
    # request on either side: both request layers fill a missing resolution from the model config before the arm
    # (args.py:1237-1238 / omni_requests.py:1089-1090), so the route runs with the model's resolution.
    (result,) = runner.run_inference(
        [_request(tmp_path, media_dir, ModelMode.WAM, resolution=OMIT)], tmp_path / "out", pipeline=pipeline
    )
    assert result.status == "success" and result.args["resolution"] == "256"
    assert tuple(pipeline.calls[0]["action"][0]["video"][0][0].shape) == (3, CHUNK + 1, PAD_H, PAD_W)


def test_fewer_than_two_frames_is_refused_with_the_original_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # inference.py:2151-2152 at T (_get_action_resolution_and_chunk_size); num_frames=1 passes the request layer's
    # PositiveInt and fails in the arm.
    _run_rejected(
        tmp_path,
        media_dir,
        pipeline,
        ModelMode.WAM,
        ValueError,
        "'num_frames' must be >= 2 for action-conditioned inference.",
        num_frames=1,
    )


def test_a_missing_action_file_is_refused_by_the_request_layer_with_the_original_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # The request layer resolves action_path before any sample exists (common/args.py:218 == requests.py:216, wrapped
    # by the request-file loader common/args.py:1006 == requests.py:968); no sample, so no receipt.
    missing = tmp_path / "nope.json"
    request = _request(tmp_path, media_dir, ModelMode.FORWARD_DYNAMICS, action_path=str(missing))
    with pytest.raises(ValueError) as info:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    text = str(info.value)
    assert text.startswith(f"Error validating parameters from '{request}' at sample 0\nParameters: ")
    assert f"Path does not point to a file: {missing}" in text
    assert not pipeline.calls
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").rglob("sample_outputs.json"))


def test_an_unreadable_action_file_fails_in_the_action_arm_with_the_json_module_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # action.py:104 at T (json.loads of the action file) -- the json module's own text on both sides.
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    _run_rejected(
        tmp_path,
        media_dir,
        pipeline,
        ModelMode.FORWARD_DYNAMICS,
        json.JSONDecodeError,
        "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
        action_path=str(bad),
    )


def test_a_missing_vision_path_is_refused_with_the_declared_text(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # Declared difference (RF-032-3.md, "vision_path missing"): the original's action arm asserts bare
    # (inference.py:2200 `assert sample_args.vision_path is not None`, an AssertionError without text, so its receipt
    # reads "Error generating sample 'sample': "); the shadow names the field.
    _run_rejected(
        tmp_path,
        media_dir,
        pipeline,
        ModelMode.WAM,
        ValueError,
        "'vision_path' is required for model_mode='wam'.",
        vision_path=OMIT,
    )


def test_source_below_the_tokenizer_stride_keeps_one_latent_row(
    tmp_path: Path, media_dir: Path, pipeline: ActionRecordingPipeline
) -> None:
    # Review thread 49e5da96 on tracked change: an 8 x 8 clip under the stride-16 tokenizer reached the executor with a zero
    # geometry; the original's latent crop keeps max(orig // 16, 1) = 1 row and column, so the route asks for 16 x 16.
    torchvision_io = pytest.importorskip("torchvision.io")
    tiny = _synthetic_pixels(CLIP_FRAMES)[:, :8, :8, :]  # [T,8,8,3]
    torchvision_io.write_video(str(tmp_path / "tiny.mp4"), torch.from_numpy(tiny.copy()), fps=FPS)
    (result,) = runner.run_inference(
        [_request(tmp_path, media_dir, ModelMode.WAM, vision_path=str(tmp_path / "tiny.mp4"))],
        tmp_path / "out",
        pipeline=pipeline,
    )
    assert result.status == "success"
    call = pipeline.calls[-1]
    assert (call["height"], call["width"]) == (16, 16)
    assert call["action"][0]["image_size"].reshape(-1)[2:].tolist() == [8.0, 8.0]
