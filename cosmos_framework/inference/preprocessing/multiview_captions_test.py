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

"""Caption chunks and per-view prompts of the standalone multiview route (RF-032-MV MV2a).

Synthetic 2-camera caption files in BOTH MADS schemas (style-keyed list, ``caption_structured`` dict; 2 chunks each, a
cross-camera span mismatch refused as legacy), the chunk frame count, the chunk sample args, the per-view prompt assembly
(truncated duration, resolution text, the list-aware WSM emphasis), the negative-prompt rules (D17) and the manifest entry;
then the real eval sample: the per-view prompts the route assembles EQUAL legacy T_mv's resolved ``caption_chunks[0].prompt``
in the MV0 outputs (``rf032_mv_20261026/out/tmv_{t2v,i2v}93_A/<sample>/0/sample_outputs.json``), skipped when the Lustre
evidence is absent.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.datasets.generator.multiview.caption_chunks import LEGACY_CAPTION_KEYS
from cosmos_framework.inference.preprocessing import multiview_captions as captions
from cosmos_framework.inference.preprocessing import prompts
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, OmniSampleOverrides
from cosmos_framework.inference.preprocessing.omni_requests_legacy_fields_test import _model_config
from cosmos_framework.inference.preprocessing.samples import _fallback_seed

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CAMERAS = ("camera_cross_left_120fov", "camera_front_wide_120fov")  # non-canonical MADS order (ids 5, 0)
RIG_PREFIX_2 = (
    "This multiview driving sequence contains time-aligned recordings from 2 vehicle-mounted cameras: "
    "left-side wide-angle camera (left-facing, 120° FOV); front wide-angle camera (forward-facing, 120° FOV)."
)
HEADERS_2 = (
    "\n\nThe description below is for the left-side wide-angle camera mounted on the vehicle. "
    "This camera is facing left and has a 120° field of view:\n\n",
    "\n\nThe description below is for the front wide-angle camera mounted on the vehicle. "
    "This camera is facing forward and has a 120° field of view:\n\n",
)
WSM_EMPHASIS = (
    " Follow the wsm control videos precisely for every camera view: shape, contour, position, and motion must "
    "align with the wsm signal at every frame."
)



def _style_keyed(chunks: list[tuple[int, int, dict[str, str]]]) -> list[dict[str, Any]]:
    return [{"frame_range": [start, end_inclusive], "captions": styles} for start, end_inclusive, styles in chunks]


def _structured(chunks: list[tuple[int, int, str]]) -> dict[str, Any]:
    return {
        "caption_structured": {
            f"chunk_{start}_{end}": {"caption": caption, "start_frame": start, "end_frame": end}
            for start, end, caption in chunks
        }
    }


def _write(path: Path, payload: Any) -> str:
    path.write_text(json.dumps(payload))
    return str(path)


def _request(
    tmp_path: Path, caption_payloads: dict[str, Any], *, mode: str = "text2video", **fields: Any
) -> OmniSampleOverrides:
    views = []
    for camera in CAMERAS:
        control = tmp_path / f"{camera}_ctrl.mp4"
        control.write_bytes(b"")
        views.append(
            {
                "camera_key": camera,
                "control_path": str(control),
                "caption_path": _write(tmp_path / f"{camera}.json", caption_payloads[camera]),
            }
        )
    request = OmniSampleOverrides(
        name="mv",
        output_dir=tmp_path / "out",
        model_mode=mode,
        resolution="480",
        prompt="",
        wsm={},
        multiview={
            "views": views,
            "load_caption_from_data": True,
            "caption_style": "long",
            **fields.pop("multiview", {}),
        },
        **fields,
    )
    return request


def _sample(tmp_path: Path, caption_payloads: dict[str, Any], **fields: Any) -> OmniSampleArgs:
    return _request(tmp_path, caption_payloads, **fields).build_sample(model_config=_model_config())


def _two_chunk_payloads(*, mismatch: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Style-keyed and structured files for both cameras: chunk 0 = [0, 300), chunk 1 = [300, 651) (or [300, 652) on
    the second camera when ``mismatch``), long/medium/short styles with the ``long`` text winning."""
    end_1 = 652 if mismatch else 651
    style_keyed = {
        CAMERAS[0]: _style_keyed(
            [
                (0, 299, {"short": "s0a", "medium": "m0a", "long": " Left long 0. "}),
                (300, 650, {"long": "Left long 1."}),
            ]
        ),
        CAMERAS[1]: _style_keyed(
            [
                (0, 299, {"short": "s0b", "medium": "m0b", "long": "Front long 0."}),
                (300, end_1 - 1, {"short": "s1b", "medium": "unused medium", "long": "Front medium 1."}),
            ]
        ),
    }
    structured = {
        CAMERAS[0]: _structured([(300, 651, "Left long 1."), (0, 300, " Left long 0. ")]),  # key order ≠ span order
        CAMERAS[1]: _structured([(0, 300, "Front long 0."), (300, end_1, "Front medium 1.")]),
    }
    return style_keyed, structured


# --- loading (legacy inference.py:3818-3823 through the retained reader) ------------------------------------------------


def test_legacy_caption_keys_pin() -> None:
    """Low-level asset tools retain this fallback order; inference requires caption_style."""
    assert LEGACY_CAPTION_KEYS == ("long", "av_long", "medium", "av_medium", "short", "av_short")


@pytest.mark.parametrize("schema", ["style_keyed", "structured"])
def test_every_chunk_is_loaded_and_validated_then_chunk_zero_is_kept(tmp_path: Path, schema: str) -> None:
    style_keyed, structured = _two_chunk_payloads()
    sample = _sample(tmp_path, style_keyed if schema == "style_keyed" else structured)
    chunks = captions.load_caption_chunks(sample)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert (chunk.index, chunk.frame_start, chunk.frame_end) == (0, 0, 300)  # style-keyed end-inclusive -> +1
    # view_prompts = view_caption_texts(format_separate_view_captions(...)) in request order, raw captions stripped.
    assert chunk.view_prompts == [
        RIG_PREFIX_2 + HEADERS_2[0] + "Left long 0.",
        RIG_PREFIX_2 + HEADERS_2[1] + "Front long 0.",
    ]
    assert json.loads(chunk.prompt)["views"][0].startswith("The video is captured from a camera mounted on a car.")


def test_inference_requires_an_explicit_legacy_style(tmp_path: Path) -> None:
    style_keyed, _ = _two_chunk_payloads()
    with pytest.raises(ValueError, match="requires caption_style"):
        captions.load_caption_chunks(_sample(tmp_path, style_keyed, multiview={"caption_style": None}))


def test_full_rollout_rejects_a_later_cross_camera_span_mismatch(tmp_path: Path) -> None:
    """A rollout using every chunk requires every camera to agree on every span."""
    style_keyed, structured = _two_chunk_payloads(mismatch=True)
    for payloads in (style_keyed, structured):
        with pytest.raises(ValueError, match="Caption chunk 1 covers a different frame span per camera"):
            captions.load_caption_chunks(_sample(tmp_path, payloads, multiview={"use_first_chunk_only": False}))


@pytest.mark.parametrize("schema", ["style_keyed", "structured"])
def test_use_first_chunk_only_false_keeps_every_chunk_in_span_order(tmp_path: Path, schema: str) -> None:
    """inference.py:3818-3823 without the ``[:1]``: every chunk, span-sorted, each with its own per-camera prompts (an explicit
    style is selected for every chunk). RF-032-4 A2 lifted the D3 narrowing this node used to pin (section 42.2)."""
    style_keyed, structured = _two_chunk_payloads()
    payloads = style_keyed if schema == "style_keyed" else structured
    unpinned = _sample(tmp_path, payloads, multiview={"use_first_chunk_only": False})
    # the two spans differ (300 / 351 frames): without the request pin legacy refuses at :3830-3835 (cc:183-189), so the
    # r1 rows pin 93 -- the pin serves every chunk
    with pytest.raises(ValueError, match=r"differing frame counts \[300, 351\]"):
        captions.load_caption_chunks(unpinned)
    sample = _sample(
        tmp_path, payloads, multiview={"use_first_chunk_only": False}, num_video_frames_per_chunk=93, seed=11
    )
    chunks = captions.load_caption_chunks(sample)
    assert [(c.index, c.frame_start, c.frame_end) for c in chunks] == [(0, 0, 300), (1, 300, 651)]
    assert chunks[0].view_prompts == [
        RIG_PREFIX_2 + HEADERS_2[0] + "Left long 0.",
        RIG_PREFIX_2 + HEADERS_2[1] + "Front long 0.",
    ]
    assert chunks[1].view_prompts == [
        RIG_PREFIX_2 + HEADERS_2[0] + "Left long 1.",
        RIG_PREFIX_2 + HEADERS_2[1] + "Front medium 1.",
    ]
    assert captions.chunk_frame_count(sample, chunks) == 93  # the request pin serves every chunk (:3830-3835)
    assert captions.chunk_sample_args(sample, chunks[1], chunk_frame_count=93, condition_frame_indexes=[0]).seed == 12


@pytest.mark.parametrize("schema", ["style_keyed", "structured"])
def test_first_caption_paragraph_only_trims_each_camera_before_its_header_and_the_causal_entry_ignores_it(
    tmp_path: Path, schema: str
) -> None:
    """inference.py:4162-4165: the flag reaches the per-view reader, which keeps each camera's opening paragraph (the first
    timestamped span, else the first blank-line paragraph) before the rig prefix and the camera header are added. The causal
    entry reads the same files without it (scripts/inference_simulation.py:303), so ``causal`` keeps the whole caption."""
    whole = ("[0-2s] A car approaches. [2-5s] It turns.", "Front opening.\n\nFront detail.")
    opening = ("[0-2s] A car approaches.", "Front opening.")
    if schema == "style_keyed":
        payloads = {camera: _style_keyed([(0, 299, {"long": text})]) for camera, text in zip(CAMERAS, whole)}
    else:
        payloads = {camera: _structured([(0, 300, text)]) for camera, text in zip(CAMERAS, whole)}
    sample = _sample(tmp_path, payloads, multiview={"first_caption_paragraph_only": True})
    assert sample.multiview.first_caption_paragraph_only is True

    (trimmed,) = captions.load_caption_chunks(sample)
    assert trimmed.view_prompts == [RIG_PREFIX_2 + HEADERS_2[index] + opening[index] for index in range(2)]
    assert "It turns." not in trimmed.prompt and "Front detail." not in trimmed.prompt

    (causal,) = captions.load_caption_chunks(sample, causal=True)
    assert causal.view_prompts == [RIG_PREFIX_2 + HEADERS_2[index] + whole[index] for index in range(2)]
    # the flag off is the whole caption on both arms: the causal arm reads exactly what an unflagged request reads
    unflagged = _sample(tmp_path, payloads)
    for arm in (False, True):
        (chunk,) = captions.load_caption_chunks(unflagged, causal=arm)
        assert (chunk.prompt, chunk.view_prompts) == (causal.prompt, causal.view_prompts)
    # a recorded control window (main's fixed-caption session, no legacy counterpart) keeps the flag on the causal entry
    windowed = sample.model_copy(update={"multiview": sample.multiview.model_copy(update={"control_frame_start": 0})})
    (held,) = captions.load_caption_chunks(windowed, causal=True)
    assert held.view_prompts == trimmed.view_prompts


def test_a_camera_without_a_caption_file_is_refused_as_legacy(tmp_path: Path) -> None:
    style_keyed, _ = _two_chunk_payloads()
    sample = _sample(tmp_path, style_keyed)
    views = list(sample.multiview.views)
    views[1] = views[1].model_copy(update={"caption_path": None})
    uncaptioned = sample.model_copy(update={"multiview": sample.multiview.model_copy(update={"views": views})})
    with pytest.raises(ValueError, match="needs a caption for camera 'camera_front_wide_120fov'"):
        captions.load_caption_chunks(uncaptioned)


# --- chunk frame count + chunk sample args (legacy inference.py:3830-3835, :1805, :1863-1872) -------------------------


def _chunk(
    index: int = 0, start: int = 0, end: int = 300, prompt: str = "merged", views: list[str] | None = None
) -> Any:
    return SimpleNamespace(
        index=index, frame_start=start, frame_end=end, prompt=prompt, view_prompts=views, frame_ranges_by_camera=None
    )


def test_chunk_frame_count_is_the_request_pin_or_the_snapped_caption_span(tmp_path: Path) -> None:
    style_keyed, _ = _two_chunk_payloads()
    request = _request(tmp_path, style_keyed)
    sample = request.build_sample(model_config=_model_config())
    assert (
        sample.num_video_frames_per_chunk is None
    )  # the 93-frame transfer default is skipped under load_caption_from_data
    # tokenizer snap 1 + 4 * ((span - 1) // 4): the eval bundle's three chunk-0 spans
    assert captions.chunk_frame_count(sample, [_chunk(end=300)]) == 297
    assert captions.chunk_frame_count(sample, [_chunk(end=351)]) == 349
    assert captions.chunk_frame_count(sample, [_chunk(end=354)]) == 353
    assert captions.chunk_frame_count(sample, [_chunk(start=4, end=9)]) == 5
    # Reusing a request must not turn the default num_frames into an explicit pin.
    rebuilt = request.build_sample(model_config=_model_config())
    assert request.num_frames is None and captions.chunk_frame_count(rebuilt, [_chunk(end=351)]) == 349
    pinned = _sample(
        tmp_path,
        style_keyed,
        num_frames=121,
        num_video_frames_per_chunk=93,
        multiview={"use_first_chunk_only": False},
    )
    assert captions.chunk_frame_count(pinned, [_chunk(end=300)]) == 93
    with pytest.raises(ValueError, match="differing frame counts"):
        captions.chunk_frame_count(sample, [_chunk(end=300), _chunk(index=1, start=300, end=651)])


@pytest.mark.parametrize(("num_frames", "aligned"), [(121, 121), (200, 201)])
def test_explicit_num_frames_selects_the_first_caption_chunk_length(
    tmp_path: Path, num_frames: int, aligned: int
) -> None:
    payloads = {camera: _structured([(0, 351, "A driving scene.")]) for camera in CAMERAS}
    sample = _sample(tmp_path, payloads, num_frames=num_frames)
    chunks = captions.load_caption_chunks(sample)
    assert sample.num_frames == aligned
    assert captions.chunk_frame_count(sample, chunks) == aligned


def test_multichunk_num_frames_requires_a_chunk_length(tmp_path: Path) -> None:
    payloads, _ = _two_chunk_payloads()
    with pytest.raises(ValueError, match="num_video_frames_per_chunk"):
        _sample(tmp_path, payloads, num_frames=121, multiview={"use_first_chunk_only": False})


def test_requested_frames_require_caption_coverage(tmp_path: Path) -> None:
    payloads = {camera: _structured([(0, 93, "A driving scene.")]) for camera in CAMERAS}
    sample = _sample(tmp_path, payloads, num_frames=121)
    with pytest.raises(ValueError, match="uncovered frame range"):
        captions.load_caption_chunks(sample)


def test_chunk_sample_args_carry_the_chunk_prompt_frames_indexes_and_seed(tmp_path: Path) -> None:
    style_keyed, _ = _two_chunk_payloads()
    sample = _sample(tmp_path, style_keyed, seed=42)
    chunk = _chunk(index=0, prompt="the merged prompt")
    chunk_sample = captions.chunk_sample_args(sample, chunk, chunk_frame_count=297, condition_frame_indexes=[0])
    assert (
        chunk_sample.prompt,
        chunk_sample.num_frames,
        chunk_sample.condition_frame_indexes_vision,
        chunk_sample.seed,
    ) == (
        "the merged prompt",
        297,
        [0],
        42,
    )
    assert (sample.prompt, sample.num_frames, sample.condition_frame_indexes_vision) == ("", 93, [])  # untouched
    assert (
        captions.chunk_sample_args(sample, _chunk(index=2), chunk_frame_count=1, condition_frame_indexes=[]).seed == 44
    )
    unseeded = _sample(tmp_path, style_keyed)
    assert unseeded.seed is None
    assert captions.chunk_sample_args(
        unseeded, chunk, chunk_frame_count=1, condition_frame_indexes=[]
    ).seed == _fallback_seed(unseeded)


# --- per-view prompts (legacy inference.py:1044-1059, :1355-1407, :2127-2141) ------------------------------------------


def test_per_view_captions_get_truncated_duration_resolution_and_the_emphasis_sentence(tmp_path: Path) -> None:
    style_keyed, _ = _two_chunk_payloads()
    sample = _sample(tmp_path, style_keyed)
    chunk = captions.load_caption_chunks(sample)[0]
    chunk_sample = captions.chunk_sample_args(sample, chunk, chunk_frame_count=297, condition_frame_indexes=[])
    width, height = chunk_sample.vision_size
    result = captions.per_view_captions(chunk_sample, chunk.view_prompts, h=height, w=width)
    tail = (
        "\n\nMeta: The video is 29.0 seconds long and is of 10 FPS. This video is of 480x832 resolution." + WSM_EMPHASIS
    )
    assert result.captions == [view_prompt.strip() + tail for view_prompt in chunk.view_prompts]
    assert result.negative_caption is None and result.system_prompt is None
    # 93 pinned frames -> int(9.3) = 9 whole seconds; emphasis off -> bare metadata text; system prompt passes through.
    short = captions.chunk_sample_args(sample, chunk, chunk_frame_count=93, condition_frame_indexes=[])
    assert (
        captions.per_view_captions(short, chunk.view_prompts, h=height, w=width)
        .captions[0]
        .endswith(
            "\n\nMeta: The video is 9.0 seconds long and is of 10 FPS. This video is of 480x832 resolution."
            + WSM_EMPHASIS
        )
    )
    plain = captions.per_view_captions(
        short.model_copy(update={"emphasize_control_in_prompt": False}),
        chunk.view_prompts,
        h=height,
        w=width,
        system_prompt="SYS",
    )
    assert plain.captions[1].endswith(
        "\n\nMeta: The video is 9.0 seconds long and is of 10 FPS. This video is of 480x832 resolution."
    )
    assert plain.system_prompt == "SYS"
    with pytest.raises(ValueError, match="no camera captions"):
        captions.per_view_captions(short, [], h=height, w=width)
    with pytest.raises(ValueError, match="received 1 prompts for 2 camera views"):
        captions.per_view_captions(short, ["one"], h=height, w=width)


def test_top_level_negative_prompt_is_discarded_with_legacy_warning_and_per_view_negative_is_one_caption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D17: the request's ``negative_prompt`` is ignored (one warning) when captions are packed per view; a
    ``per_view_negative_prompt`` becomes one formatted negative caption without the emphasis (expanded per camera by the model)."""
    style_keyed, _ = _two_chunk_payloads()
    sample = _sample(tmp_path, style_keyed, negative_prompt="The video shows macroblocking artifacts.")
    chunk = captions.load_caption_chunks(sample)[0]
    chunk_sample = captions.chunk_sample_args(sample, chunk, chunk_frame_count=93, condition_frame_indexes=[])
    warnings: list[str] = []
    monkeypatch.setattr(captions.log, "warning", warnings.append)
    result = captions.per_view_captions(chunk_sample, chunk.view_prompts, h=480, w=832)
    assert result.negative_caption is None
    assert warnings == [
        "Ignoring negative_prompt: this checkpoint tokenizes one caption per camera, and its "
        "unconditional branch uses an empty caption per camera, as training's dropout did."
    ]
    with_negative = chunk_sample.model_copy(update={"per_view_negative_prompt": "No people"})
    warnings.clear()
    result = captions.per_view_captions(with_negative, chunk.view_prompts, h=480, w=832)
    assert (
        result.negative_caption
        == "No people\n\nMeta: The video is 9.0 seconds long and is of 10 FPS. This video is of 480x832 resolution."
    )
    assert warnings == [] and all(caption.endswith(WSM_EMPHASIS) for caption in result.captions)
    # An empty per-view negative is "set" (no warning about the top-level one) but emits no negative caption, as legacy.
    empty = chunk_sample.model_copy(update={"per_view_negative_prompt": ""})
    assert captions.per_view_captions(empty, chunk.view_prompts, h=480, w=832).negative_caption is None
    assert warnings == []


def test_prompt_formatter_truncates_the_duration_only_when_asked() -> None:
    kwargs: dict[str, Any] = {
        "fps": 10,
        "num_frames": 93,
        "duration_template": "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS.",
        "resolution_template": "This video is of {height}x{width} resolution.",
        "h": 480,
        "w": 832,
    }
    assert prompts._format_prompt_with_template("A road.", **kwargs) == (
        "A road.\n\nMeta: The video is 9.3 seconds long and is of 10 FPS. This video is of 480x832 resolution."
    )
    assert prompts._format_prompt_with_template("A road.", truncate_duration=True, **kwargs) == (
        "A road.\n\nMeta: The video is 9.0 seconds long and is of 10 FPS. This video is of 480x832 resolution."
    )


def test_manifest_entry_follows_legacy(tmp_path: Path) -> None:
    chunk = _chunk(index=0, start=0, end=300, prompt="merged", views=["a", "b"])
    assert captions.caption_chunk_manifest_entry(
        chunk, condition_frame_indexes=[0], chunk_frame_count=93, per_view_captions=True
    ) == {
        "index": 0,
        "frame_range": [0, 299],
        "frame_ranges_by_camera": {},
        "prompt": ["a", "b"],
        "condition_frame_indexes_vision": [0],
        "num_frames": 93,
    }
    assert (
        captions.caption_chunk_manifest_entry(
            chunk, condition_frame_indexes=[], chunk_frame_count=297, per_view_captions=False
        )["prompt"]
        == "merged"
    )


# --- the AV multiview system prompt (D5 β; legacy datasets/augmentors/text_tokenizer.py:133-148) ------------------------


def test_av_multiview_system_prompt_is_one_literal_with_pinned_digest() -> None:
    """The ruling's shape without the legacy worktree: the module holds the symbol as ONE string literal and neither WSM
    part by name; the text is 816 characters, sha256 dc53ab49... (T f29a23915ed)."""
    prompt = captions._SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
    assert (len(prompt), hashlib.sha256(prompt.encode()).hexdigest()) == (
        816,
        "dc53ab49a5fd07006582ff0ef6e60465492e4b171093840402b995cc072d177d",
    )
    assigned: dict[str, ast.expr] = {
        target.id: statement.value
        for statement in ast.parse(Path(captions.__file__).read_text()).body
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    assert isinstance(assigned["_SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER"], ast.Constant)
    assert not {name for name in assigned if name.startswith("_AV_WSM_")}


# --- the real eval sample against legacy's MV0 outputs ------------------------------------------------------------------




def test_opening_chunk_ignores_later_camera_failures(tmp_path: Path) -> None:
    payloads = {
        camera: {"chunks": [{"start_frame": 0, "end_frame": 351, "caption": f"Opening {camera}"}], "complete": False}
        for camera in CAMERAS
    }
    payloads[CAMERAS[0]]["chunks"].append({"start_frame": 351, "end_frame": 600, "caption": "Later"})
    (chunk,) = captions.load_caption_chunks(_sample(tmp_path, payloads))
    assert (chunk.frame_start, chunk.frame_end) == (0, 351)
    payloads[CAMERAS[1]]["chunks"][0]["start_frame"] = 351
    payloads[CAMERAS[1]]["chunks"][0]["end_frame"] = 600
    with pytest.raises(ValueError, match="uncovered frame range"):
        captions.load_caption_chunks(_sample(tmp_path, payloads))


@pytest.mark.parametrize("first_only", [False, True])
def test_failed_middle_chunk_only_blocks_full_rollout(tmp_path: Path, first_only: bool) -> None:
    payloads = {
        camera: {
            "chunks": [
                {"start_frame": 0, "end_frame": 351, "caption": "Opening."},
                {"start_frame": 700, "end_frame": 1051, "caption": "Later."},
            ],
            "failed_chunks": [{"start_frame": 351, "end_frame": 700}],
        }
        for camera in CAMERAS
    }
    sample = _sample(tmp_path, payloads, num_video_frames_per_chunk=297, multiview={"use_first_chunk_only": first_only})
    if first_only:
        assert len(captions.load_caption_chunks(sample)) == 1
    else:
        with pytest.raises(ValueError, match=rf"{CAMERAS[0]}.*uncovered frame range \[351, 700\)"):
            captions.load_caption_chunks(sample)


@pytest.mark.parametrize("generated_frames", [297, None])
def test_different_opening_ends_cover_the_generated_window(tmp_path: Path, generated_frames: int | None) -> None:
    payloads = {
        camera: {"chunks": [{"start_frame": 0, "end_frame": end, "caption": camera}]}
        for camera, end in zip(CAMERAS, [351, 400], strict=True)
    }
    sample = _sample(tmp_path, payloads, num_video_frames_per_chunk=generated_frames)
    (chunk,) = captions.load_caption_chunks(sample)
    assert captions.chunk_frame_count(sample, [chunk]) == (297 if generated_frames else 349)
    record = captions.caption_chunk_manifest_entry(
        chunk, condition_frame_indexes=[], chunk_frame_count=297, per_view_captions=True
    )
    assert record["frame_ranges_by_camera"] == {CAMERAS[0]: [0, 350], CAMERAS[1]: [0, 399]}


def test_opening_caption_must_cover_generated_frames(tmp_path: Path) -> None:
    payloads = {
        camera: {"chunks": [{"start_frame": 0, "end_frame": end, "caption": camera}]}
        for camera, end in zip(CAMERAS, [351, 200], strict=True)
    }
    sample = _sample(tmp_path, payloads, num_video_frames_per_chunk=297)
    with pytest.raises(ValueError, match=rf"{CAMERAS[1]}.*uncovered frame range \[200, 297\)"):
        captions.load_caption_chunks(sample)


def test_failed_opening_export_names_camera_and_window(tmp_path: Path) -> None:
    payloads = {camera: {"chunks": [], "failed_chunks": [{"start_frame": 0, "end_frame": 400}]} for camera in CAMERAS}
    with pytest.raises(ValueError, match=rf"{CAMERAS[0]}.*uncovered frame range \[0, 297\)"):
        captions.load_caption_chunks(_sample(tmp_path, payloads, num_video_frames_per_chunk=297))


def test_multiview_chunk_seed_wraps_at_uint32_limit(tmp_path: Path) -> None:
    payloads, _ = _two_chunk_payloads()
    sample = _sample(tmp_path, payloads, seed=2**32 - 1)
    result = captions.chunk_sample_args(sample, _chunk(index=1), chunk_frame_count=1, condition_frame_indexes=[])
    assert result.seed == 0
