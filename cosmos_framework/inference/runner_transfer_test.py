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

"""CPU end-to-end of single-view Transfer on the standalone route (RF-032-4 T1 admission + T2 generation + T3 chunk loop) through
``run_inference`` with the ``RecordingPipeline`` of ``runner_test.py``: a hint request is admitted, downloaded and generated chunk by
chunk with the executor's ``control=`` request entry, the Transfer system prompt and the emphasis sentence, its output trimmed to the
control length and saved at the original's fps beside one ``control_<hint>`` clip per hint; an SF-DMD student snapshot is refused
before any request is read (D-T1-9) -- lifted by T4 block 2: the student is now admitted (see the two admission nodes at the end)."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_TRANSFER
from cosmos_framework.inference import runner
from cosmos_framework.inference.preprocessing import control_requests
from cosmos_framework.inference.preprocessing import requests as request_module
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.control_media_test import write_ffv1_video
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.inference.runner_test import (
    FakeGuardrails,
    RecordingPipeline,
    _request,
    _snapshot,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def pipeline(tmp_path: Path) -> RecordingPipeline:
    return RecordingPipeline(_snapshot(tmp_path))


def _control(tmp_path: Path) -> Path:
    path = tmp_path / "control.mkv"
    write_ffv1_video(path, np.zeros((5, 32, 48, 3), dtype=np.uint8), fps=12)
    return path


def _run_skipped(tmp_path: Path, pipeline: RecordingPipeline, path: Path) -> dict[str, Any]:
    """A lone request refused under ``skip_invalid_samples``: its receipt is written, then the run fails (all skipped)."""
    with pytest.raises(ValueError, match="All 1 inference samples were skipped"):
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline, skip_invalid_samples=True)
    return json.loads((tmp_path / "out" / "sample" / "sample_outputs.json").read_text())


def _named_request(tmp_path: Path, name: str, **fields: Any) -> Path:
    """``_request`` under its own file and sample name (several requests in one run)."""
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"name": name, "prompt": "A red cube.", "num_frames": 1, **fields}))
    return path


def _clip(tmp_path: Path, name: str, pixels: np.ndarray, suffix: str = ".mkv") -> Path:
    path = tmp_path / f"{name}{suffix}"
    write_ffv1_video(path, pixels, fps=12)
    return path


def _decoded_frames(path: Path) -> int:
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def _output_dir(out: Path, name: str = "sample") -> Path:
    """A generated sample's own directory (one output: ``<name>/0``)."""
    return out / name


def _written_sample(out: Path, name: str = "sample") -> OmniSampleArgs:
    return OmniSampleArgs.model_validate_json((_output_dir(out, name) / "sample_args.json").read_text())


def _only_entry(pipeline: RecordingPipeline) -> tuple[dict[str, Any], dict[str, Any]]:
    (call,) = pipeline.calls
    (entry,) = call["control"]
    return call, entry


def test_a_hint_request_generates_one_chunk_through_the_executor(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    path = _request(tmp_path, num_frames=17, resolution="256", depth={"control_path": str(_control(tmp_path))})
    out = tmp_path / "out"
    outputs = runner.run_inference([path], out, pipeline=pipeline)
    assert [o.status for o in outputs] == ["success"]
    call, entry = _only_entry(pipeline)
    # legacy transfer.py:2047-2049: the 5-frame control is padded to the default 93-frame chunk (tcf 4)
    assert call["num_frames"] == 93
    # transfer.py:2040: output_fps = input_fps if a vision_path was read, else float(sample.fps) (24 by the shipped defaults)
    assert call["fps"] == 24.0 and isinstance(call["fps"], float)
    assert call["system_prompt"] == _SYSTEM_PROMPT_TRANSFER
    assert call["conditioning_images"] == [None]
    assert "condition_frame_indexes_vision" not in call and "editing_sources" not in call
    (item,) = entry["items"]
    assert item.dtype == torch.bfloat16
    assert tuple(item.shape) == (3, 93, call["height"], call["width"])
    assert entry["weights"] == [1.0]
    assert entry["condition_frame_indexes"] == []
    assert entry["control_guidance"] == 1.0
    # transfer.py:2277: the decoded chunk is trimmed to the control length before it is saved
    assert _decoded_frames(_output_dir(out) / "vision.mp4") == 5
    receipt = json.loads((_output_dir(out) / "sample_outputs.json").read_text())
    assert receipt["status"] == "success"


def test_a_url_control_is_downloaded_before_generation(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []

    def fake_fetch(url: str, path: Path) -> None:
        fetched.append(url)
        path.write_bytes(_control(tmp_path).read_bytes())

    monkeypatch.setattr(request_module, "_download_file_url", fake_fetch)
    url = "https://example.invalid/controls/control_depth.mkv"
    path = _request(tmp_path, num_frames=17, resolution="256", depth={"control_path": url})
    outputs = runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert [o.status for o in outputs] == ["success"] and len(pipeline.calls) == 1
    assert fetched == [url]
    downloaded = tmp_path / "out" / "sample" / "inputs" / "transfer_control.mkv"  # legacy name: args.py:298
    assert downloaded.is_symlink() and downloaded.exists()


def test_the_prompt_carries_the_emphasis_sentence_after_formatting(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    sentence = control_requests.append_control_emphasis("", [TransferHintKey.DEPTH]).strip()
    control = str(_control(tmp_path))
    runner.run_inference(
        [_request(tmp_path, num_frames=17, resolution="256", depth={"control_path": control})],
        tmp_path / "out",
        pipeline=pipeline,
    )
    (prompt,) = pipeline.calls[0]["prompts"]
    # legacy transfer.py:2122-2134: the sentence follows the formatted prompt (emphasize_control_in_prompt defaults to True)
    assert prompt.endswith(" " + sentence) and len(prompt) > len(sentence) + 1
    runner.run_inference(
        [
            _request(
                tmp_path,
                num_frames=17,
                resolution="256",
                depth={"control_path": control},
                emphasize_control_in_prompt=False,
            )
        ],
        tmp_path / "out2",
        pipeline=pipeline,
    )
    (plain,) = pipeline.calls[1]["prompts"]
    assert "Follow the depth control video" not in plain
    assert prompt == plain.rstrip() + " " + sentence


def test_two_controls_are_weighted_and_ordered_by_hint_enum(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    edge = _clip(tmp_path, "edge", np.zeros((5, 32, 48, 3), dtype=np.uint8))
    seg = _clip(tmp_path, "seg", np.full((5, 32, 48, 3), 255, dtype=np.uint8))
    # seg is written first: the order the model sees is TransferHintKey order (edge before seg), not the JSON order
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        seg={"control_path": str(seg), "weight": 7.0},
        edge={"control_path": str(edge), "weight": 3.0},
    )
    out = tmp_path / "out"
    runner.run_inference([path], out, pipeline=pipeline)
    _, entry = _only_entry(pipeline)
    # transfer.py:881-889: the raw weights normalised to sum to 1
    assert entry["weights"] == [0.3, 0.7]
    assert list(control_requests.transfer_hints(_written_sample(out))) == [TransferHintKey.EDGE, TransferHintKey.SEG]
    edge_item, seg_item = entry["items"]
    assert torch.all(edge_item == -1.0) and torch.all(seg_item == 1.0)


def test_a_multi_chunk_request_runs_the_loop_and_writes_the_control_clip(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = [-0.5, 0.0, 0.5, 0.75]

    def per_chunk(captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
        pipeline.calls.append({"prompts": captions, **kwargs})
        shape = (1, 3, kwargs["num_frames"], kwargs["height"], kwargs["width"])
        return [torch.full(shape, values[len(pipeline.calls) - 1], dtype=torch.float32)]

    monkeypatch.setattr(pipeline, "generate", per_chunk)
    control = _clip(tmp_path, "control17", np.zeros((17, 32, 48, 3), dtype=np.uint8))
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        depth={"control_path": str(control)},
        num_video_frames_per_chunk=5,
    )
    out = tmp_path / "out"
    outputs = runner.run_inference([path], out, pipeline=pipeline, debug=True)
    assert [o.status for o in outputs] == ["success"]
    # transfer.py:2047-2049, :356-367: 17 frames, 5 per chunk, 1 conditional -> stride 4 -> 4 chunks; :2257 seed + chunk_id
    assert len(pipeline.calls) == 4 and all(call["num_frames"] == 5 for call in pipeline.calls)
    base = pipeline.calls[0]["seed"][0]
    assert [call["seed"] for call in pipeline.calls] == [[base + k] for k in range(4)]
    assert all(len(call["prompts"]) == 1 and call["prompts"] == pipeline.calls[0]["prompts"] for call in pipeline.calls)
    # :2196-2199: chunk k conditions on chunk k-1's decode (its last frame, bf16) through condition frame 0
    for k, call in enumerate(pipeline.calls):
        (entry,) = call["control"]
        if k == 0:
            assert entry["condition_frame_indexes"] == [] and torch.all(entry["target"] == 0.0)
        else:
            assert entry["condition_frame_indexes"] == [0]
            assert torch.all(entry["target"][:, :1] == torch.tensor(values[k - 1], dtype=torch.bfloat16))
    # :2275-2277, :2311: the saved clip is the control length; :4730-4745: one control clip per hint beside it
    assert _decoded_frames(_output_dir(out) / "vision.mp4") == 17
    assert _decoded_frames(_output_dir(out) / "control_depth.mp4") == 17
    receipt = json.loads((_output_dir(out) / "sample_outputs.json").read_text())
    assert receipt["status"] == "success"
    files = [Path(f).name for f in receipt["outputs"][0]["files"]]
    assert files[-1] == "control_depth.mp4" and "vision.mp4" in files
    # :4683-4694: the dump carries the [-1, 1] clip (chunk constants in emission order) and the control clip
    dump = load_file(str(_output_dir(out) / "output.safetensors"))
    assert set(dump) == {"vision", "control_depth"}
    assert tuple(dump["vision"].shape) == (3, 17, pipeline.calls[0]["height"], pipeline.calls[0]["width"])
    assert (
        tuple(dump["control_depth"].shape) == tuple(dump["vision"].shape)
        and dump["control_depth"].dtype == torch.bfloat16
    )
    emitted = [-0.5] * 5 + [0.0] * 4 + [0.5] * 4 + [0.75] * 4
    assert [float(dump["vision"][0, t, 0, 0]) for t in range(17)] == emitted


def test_hint_samples_are_singletons_in_a_batch(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    control = str(_control(tmp_path))
    paths = [
        _named_request(tmp_path, name, num_frames=17, resolution="256", depth={"control_path": control})
        for name in ("first", "second")
    ]
    outputs = runner.run_inference(paths, tmp_path / "out", pipeline=pipeline, max_num_seqs=2)
    assert [o.status for o in outputs] == ["success", "success"]
    # legacy inference.py:3482, :4047 (D-T2-2): a Transfer sample is a batch of its own
    assert [len(call["prompts"]) for call in pipeline.calls] == [1, 1]
    assert [len(call["control"]) for call in pipeline.calls] == [1, 1]


def test_control_guidance_and_interval_reach_the_request(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        depth={"control_path": str(_control(tmp_path))},
        control_guidance=1.5,
        control_guidance_interval=[100.0, 800.0],
    )
    runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    _, entry = _only_entry(pipeline)
    assert entry["control_guidance"] == 1.5
    assert entry["control_guidance_interval"] == [100.0, 800.0]


def test_a_negative_prompt_file_beside_the_spec_is_admitted_and_read(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    (tmp_path / "negative.json").write_text(json.dumps({"caption": "blurry, low quality"}))
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        depth={"control_path": str(_control(tmp_path))},
        negative_prompt_file="negative.json",
    )
    out = tmp_path / "out"
    outputs = runner.run_inference([path], out, pipeline=pipeline)
    assert [o.status for o in outputs] == ["success"] and len(pipeline.calls) == 1
    assert _written_sample(out).negative_prompt == json.dumps({"caption": "blurry, low quality"})


def test_first_chunk_conditioning_uses_the_vision_path_prefix(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    source_pixels = np.random.default_rng(0).integers(0, 256, (5, 32, 48, 3), dtype=np.uint8)
    source = _clip(tmp_path, "source", source_pixels, suffix=".mp4")  # vision_path admits .mp4 videos only
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        model_mode="video2video",
        vision_path=str(source),
        depth={"control_path": str(_control(tmp_path))},
        num_first_chunk_conditional_frames=1,
    )
    out = tmp_path / "out"
    runner.run_inference([path], out, pipeline=pipeline)
    call, entry = _only_entry(pipeline)
    # transfer.py:876-879: one conditional pixel frame -> latent frame 0 (the request's V2V [0, 1] is not read on this path)
    assert entry["condition_frame_indexes"] == [0]
    assert call["conditioning_images"] == [None]
    assert "condition_frame_indexes_vision" not in call
    # transfer.py:2179-2187: the target's prefix is the resized source frame 0, bf16-normalised as the original
    inputs = control_requests.transfer_sample_inputs(_written_sample(out))
    expected = uint8_to_normalized_float(inputs.input_frames[:, :1], dtype=torch.bfloat16)
    assert not torch.all(expected == -1.0)
    assert torch.equal(entry["target"][:, :1], expected)
    # the vision_path's own rate is the output rate (transfer.py:2040)
    assert call["fps"] == 12.0


def test_a_video2video_hint_request_without_a_vision_path_generates_one_chunk(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    # The CF cookbook Transfer recipes' shape: video2video with a hint, no vision_path, no first-chunk conditioning.
    # legacy inference.py:4039 dispatches every hint sample without a multiview block to the Transfer path before any
    # conditioning-vs-mode check, and that path never reads condition_frame_indexes_vision.
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        model_mode="video2video",
        depth={"control_path": str(_control(tmp_path))},
    )
    outputs = runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert [o.status for o in outputs] == ["success"]
    call, entry = _only_entry(pipeline)
    assert call["conditioning_images"] == [None]
    assert entry["condition_frame_indexes"] == []


def test_an_image2image_hint_request_takes_the_transfer_path_not_the_edit(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    # legacy inference.py:4039-4049: any sample with transfer_hints (and no multiview block) goes to the Transfer path,
    # whatever its model_mode -- an image2image request with a hint is not an image edit (video editing + hints is
    # refused by the request layer: "editing_instruction and transfer hints are mutually exclusive")
    Image.new("RGB", (48, 32), color=(255, 0, 0)).save(tmp_path / "source.png")
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="256",
        model_mode="image2image",
        vision_path="source.png",
        depth={"control_path": str(_control(tmp_path))},
    )
    outputs = runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert [o.status for o in outputs] == ["success"]
    call, entry = _only_entry(pipeline)
    assert "editing_sources" not in call and call["system_prompt"] == _SYSTEM_PROMPT_TRANSFER
    assert len(entry["items"]) == 1 and call["num_frames"] == 93


def test_a_hint_request_skips_native_prompt_upsampling(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # legacy inference.py:4047-4049: the Transfer path returns before the native upsampling of the one-shot path
    # (:3731, reached at :4339); the prompt formatted for a native-upsampling sample (no metadata, inference.py:1017)
    # plus the emphasis sentence reaches the model as is
    monkeypatch.delenv("PROMPT_UPSAMPLER_ENDPOINT_URL", raising=False)
    pipeline.parallel_dims = None
    pipeline.net.reply = '```json\n{"subjects": ["a red cube"]}\n```'
    control = str(_control(tmp_path))
    path = _request(tmp_path, num_frames=17, resolution="256", depth={"control_path": control}, prompt_upsampling=True)
    out = tmp_path / "out"
    assert [o.status for o in runner.run_inference([path], out, pipeline=pipeline)] == ["success"]
    assert _written_sample(out).native_prompt_upsampling is True
    assert pipeline.net.calls == []
    expected = control_requests.append_control_emphasis("A red cube.", [TransferHintKey.DEPTH])
    assert pipeline.calls[0]["prompts"] == [expected]


def test_hint_samples_run_no_guardrail_and_write_no_sample_data_dump(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGuardrails(monkeypatch)
    path = _request(tmp_path, num_frames=17, resolution="256", depth={"control_path": str(_control(tmp_path))})
    out = tmp_path / "out"
    outputs = runner.run_inference([path], out, pipeline=pipeline, guardrails=True, debug=True)
    assert [o.status for o in outputs] == ["success"] and fake.calls == [{"offload_guardrail_models": False}]
    # D-T2-5: the original's Transfer save path ran no guardrail (inference.py:4675-4760)
    assert fake.text.seen == [] and fake.video.seen == [] and fake.blur.seen == []
    # D-T2-4: no sample_data dump (the original's get_sample_data returned {} for Transfer); the output dump is the
    # trimmed vision only
    names = {child.name for child in _output_dir(out).iterdir()}
    assert "output.safetensors" in names and not any(name.startswith("sample_data") for name in names)
    output = load_file(str(_output_dir(out) / "output.safetensors"))
    (call,) = pipeline.calls
    # legacy inference.py:4683-4687: the raw decode clamped to [-1, 1] (transfer.py:2273), trimmed (:2277) -- the
    # stub's zeros stay 0.0, where the [0, 1] display tensor would read 0.5
    # D-T2-4 (T3 half lifted): the dump carries the clip and one control_<hint> entry per hint (inference.py:4683-4694)
    assert set(output) == {"vision", "control_depth"} and output["vision"].dtype == pipeline.dtype
    assert output["control_depth"].dtype == torch.bfloat16 and tuple(output["control_depth"].shape) == tuple(
        output["vision"].shape
    )
    assert tuple(output["vision"].shape) == (3, 5, call["height"], call["width"])
    assert torch.all(output["vision"] == 0.0)
    # the saved video keeps the display mapping (1 + x) / 2: mid-grey
    av = pytest.importorskip("av")
    with av.open(str(_output_dir(out) / "vision.mp4")) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(frames) == 5 and all(abs(float(frame.mean()) - 127.5) <= 1.5 for frame in frames)


def test_the_debug_output_dump_of_a_hint_sample_is_clamped_to_the_decoder_range(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    def out_of_range(captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
        pipeline.calls.append({"prompts": captions, **kwargs})
        shape = (1, 3, kwargs["num_frames"], kwargs["height"], kwargs["width"])
        return [torch.full(shape, -3.0, dtype=pipeline.dtype)]

    monkeypatch.setattr(pipeline, "generate", out_of_range)
    path = _request(tmp_path, num_frames=17, resolution="256", depth={"control_path": str(_control(tmp_path))})
    runner.run_inference([path], tmp_path / "out", pipeline=pipeline, debug=True)
    output = load_file(str(_output_dir(tmp_path / "out") / "output.safetensors"))
    # transfer.py:2273: model.decode(...).clamp(-1, 1) is what the original dumped (-1.0, where the unclamped decode
    # reads -3.0 and the [0, 1] display tensor 0.0)
    assert output["vision"].shape[1] == 5 and torch.all(output["vision"] == -1.0)


def test_the_control_panel_widens_the_saved_clip(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    # legacy transfer.py:2314-2318: the control clips go in front of the output along the width; the dump sees the panelled clip
    control = str(_control(tmp_path))
    path = _request(
        tmp_path, num_frames=17, resolution="256", depth={"control_path": control}, show_control_condition=True
    )
    out = tmp_path / "out"
    assert [o.status for o in runner.run_inference([path], out, pipeline=pipeline, debug=True)] == ["success"]
    (call,) = pipeline.calls
    dump = load_file(str(_output_dir(out) / "output.safetensors"))
    assert tuple(dump["vision"].shape) == (3, 5, call["height"], 2 * call["width"])
    assert tuple(dump["control_depth"].shape) == (3, 5, call["height"], call["width"])
    # the control (zeros -> -1.0) on the left, the generated clip (zeros) on the right
    assert torch.all(dump["vision"][..., : call["width"]] == -1.0) and torch.all(
        dump["vision"][..., call["width"] :] == 0.0
    )
    av = pytest.importorskip("av")
    with av.open(str(_output_dir(out) / "vision.mp4")) as container:
        frame = next(iter(container.decode(video=0)))
        assert frame.width == 2 * call["width"] and frame.height == call["height"]


def test_control_guidance_at_the_legacy_default_is_admitted_on_a_plain_request(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    path = _request(tmp_path, num_frames=17, resolution="256", control_guidance=1.0)
    outputs = runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert [o.status for o in outputs] == ["success"] and len(pipeline.calls) == 1
    with pytest.raises(ValueError, match="does not support active options: control_guidance"):
        runner.run_inference(
            [_request(tmp_path, num_frames=17, resolution="256", control_guidance=1.5)],
            tmp_path / "out2",
            pipeline=pipeline,
        )


def test_a_direct_resize_request_is_generated_at_the_trained_bucket(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    # T1c: transfer_preprocessing's full-frame geometry (transfer.py:1992-1999): a 4:3 source at the 480 tier -> 736x544
    control = _clip(tmp_path, "depth", np.zeros((5, 48, 64, 3), dtype=np.uint8))
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="480",
        depth={"control_path": str(control)},
        transfer_resize_mode="direct_resize",
    )
    out = tmp_path / "out"
    assert [o.status for o in runner.run_inference([path], out, pipeline=pipeline)] == ["success"]
    call, entry = _only_entry(pipeline)
    assert (call["height"], call["width"]) == (544, 736)
    (item,) = entry["items"]
    assert item.dtype == torch.bfloat16 and tuple(item.shape) == (3, 93, 544, 736)
    receipt = json.loads((_output_dir(out) / "sample_outputs.json").read_text())
    # inference.py:590-616: the geometry receipt at model size, no native file
    geometry = receipt["outputs"][0]["content"]["transfer_geometry"]
    assert geometry["resize_mode"] == "direct_resize" and geometry["source_hw"] == [48, 64]
    assert (
        geometry["model_hw"] == [544, 736]
        and geometry["output_size"] == "model"
        and geometry["resized_hw"] == [544, 736]
    )
    assert "native_vision_file" not in receipt["outputs"][0]["content"]
    assert (
        _decoded_frames(_output_dir(out) / "vision.mp4") == 5
        and _decoded_frames(_output_dir(out) / "control_depth.mp4") == 5
    )


def test_an_original_size_request_restores_the_source_geometry_beside_the_native_clip(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    control = _clip(tmp_path, "depth", np.zeros((5, 48, 64, 3), dtype=np.uint8))
    path = _request(
        tmp_path,
        num_frames=17,
        resolution="480",
        depth={"control_path": str(control)},
        transfer_resize_mode="direct_resize",
        transfer_output_size="original",
    )
    out = tmp_path / "out"
    assert [o.status for o in runner.run_inference([path], out, pipeline=pipeline)] == ["success"]
    receipt = json.loads((_output_dir(out) / "sample_outputs.json").read_text())
    content = receipt["outputs"][0]["content"]
    files = [Path(f).name for f in receipt["outputs"][0]["files"]]
    # inference.py:588-596: vision_model (native) first, then the restored vision, then the control clip
    assert files == ["vision_model.mp4", "vision.mp4", "control_depth.mp4"]
    assert content["native_vision_file"] == str(_output_dir(out) / "vision_model.mp4")
    assert content["transfer_geometry"]["output_size"] == "original" and content["transfer_geometry"]["resized_hw"] == [
        48,
        64,
    ]
    av = pytest.importorskip("av")
    sizes = {}
    for name in ("vision_model.mp4", "vision.mp4"):
        with av.open(str(_output_dir(out) / name)) as container:
            stream = container.streams.video[0]
            sizes[name] = (stream.height, stream.width)
    assert sizes == {"vision_model.mp4": (544, 736), "vision.mp4": (48, 64)}


def _student_snapshot(tmp_path: Path, **config: Any):
    """The Transfer SF-DMD student document on top of the base snapshot: the six-key Transfer contract plus the causal stage
    the recogniser reads (``causal_training_strategy``, as the re-exported Stage-3 students carry it)."""
    base = _snapshot(tmp_path)
    student_config: dict[str, Any] = json.loads(json.dumps(base.config))
    student_config["model"]["config"].update(
        {
            "fixed_step_sampler_config": {"t_list": [1.0, 0.9375, 0.8333333333333334, 0.625]},
            "video_temporal_causal": True,
            "causal_training_strategy": "none",
            "teacher_forcing_frames_per_chunk": 1,
            "teacher_forcing_replay_policy": {
                "control_visibility": "causal",
                "controls_read_strict_past_clean_rgb": True,
                "clean_pass_causality": "frame",
            },
            **config,
        }
    )
    return dataclasses.replace(base, config=student_config)


def test_an_sf_dmd_student_snapshot_is_admitted_as_a_distilled_student(tmp_path: Path) -> None:
    """T4 block 2 lifted the T1 refusal (D-T1-9): with the autoregressive driver installed the six-key Transfer student is
    recognised before any request is read and routed to the distilled sampler. The request path does not exist, so the
    FileNotFoundError proves the run passed the admission and reached the request stage."""
    from cosmos_framework.inference.preprocessing import ar_requests

    snapshot = _student_snapshot(tmp_path)
    student = ar_requests.student_for_run(snapshot.config["model"]["config"])
    assert student is not None and student.kind == "SF_DMD" and student.sampler_mode == "distilled"
    assert student.is_sf_dmd_transfer and student.distilled_num_steps == 4
    pipeline = RecordingPipeline(snapshot)
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        runner.run_inference([missing], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls == []


def test_action_condition_on_a_text2video_request_is_refused_at_admission(tmp_path: Path) -> None:
    """The refusal that remains on the autoregressive route: action_condition=True selects the forward_dynamics loop
    (legacy inference.py:4129-4130), which needs an action-mode request on this route; a text2video request with it is
    refused by the admission, before the driver runs."""
    from cosmos_framework.inference.preprocessing import ar_requests

    # a Stage-1 TF student (no fixed sampler, two frames per chunk): the generic text2video loop would be admitted
    snapshot = _student_snapshot(
        tmp_path,
        fixed_step_sampler_config=None,
        causal_training_strategy="teacher_forcing",
        teacher_forcing_frames_per_chunk=2,
    )
    pipeline = RecordingPipeline(snapshot)
    request = _request(tmp_path, action_condition=True, num_frames=93)  # a video request: the text2video loop
    with pytest.raises(ValueError) as excinfo:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    # the inferencer prefixes generation errors with the sample name; the admission message is carried verbatim
    assert str(excinfo.value).endswith(ar_requests.AR_ACTION_CONDITION_REQUIRES_ACTION_MODE)
    assert pipeline.calls == []


def test_a_sigma_diffusion_forcing_request_reaches_the_autoregressive_dispatch_through_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """legacy inference.py:4411-4417: a single-view causal request may set ``sigma_diffusion_forcing`` in its file; the
    entry admits it for a recognised student and the dispatch (which applies the override) receives the value. A
    bidirectional checkpoint keeps the released refusal."""
    from cosmos_framework.inference import ar_dispatch

    received: list[tuple[float | None, bool]] = []

    def record(sample: OmniSampleArgs, **kwargs: Any) -> request_module.SampleOutputs:
        received.append((sample.sigma_diffusion_forcing, sample.autoregressive))
        return request_module.SampleOutputs(args=sample.model_dump(mode="json"), outputs=[])

    monkeypatch.setattr(ar_dispatch, "run_autoregressive_sample", record)
    snapshot = _student_snapshot(  # the Stage-1 TF student of the node above
        tmp_path,
        fixed_step_sampler_config=None,
        causal_training_strategy="teacher_forcing",
        teacher_forcing_frames_per_chunk=2,
    )
    pipeline = RecordingPipeline(snapshot)
    request = _request(tmp_path, sigma_diffusion_forcing=0.5, num_frames=93)
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert [result.status for result in results] == ["success"]
    assert received == [(0.5, True)] and pipeline.calls == []
    assert _written_sample(tmp_path / "out").sigma_diffusion_forcing == 0.5

    bidirectional = RecordingPipeline(_snapshot(tmp_path))
    with pytest.raises(ValueError, match="does not support active options: sigma_diffusion_forcing"):
        runner.run_inference([request], tmp_path / "plain", pipeline=bidirectional)
    assert received == [(0.5, True)] and bidirectional.calls == []
