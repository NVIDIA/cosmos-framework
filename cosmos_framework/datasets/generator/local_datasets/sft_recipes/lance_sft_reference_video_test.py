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

"""CPU tests for the R2V reader and the full-span sampling it uses."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import pytest
import torch
from PIL import Image

from cosmos_framework.datasets.generator.local_datasets.sft_recipes import (
    lance_sft_reference_video as r2v,
)
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.lance_sft_video import (
    LanceSFTVideoDataset,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _png(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _reader(**attributes) -> r2v.LanceSFTReferenceVideoDataset:
    """A reader with only the attributes the tested methods read (no Lance table or tokenizer)."""
    reader = object.__new__(r2v.LanceSFTReferenceVideoDataset)
    defaults = dict(
        picture_uris_column="picture_uris_json",
        max_reference_images=None,
        max_reference_pixels=r2v.DEFAULT_MAX_REFERENCE_PIXELS,
        reference_size_divisor=r2v.DEFAULT_REFERENCE_SIZE_DIVISOR,
        credential_path="unused",
        caption_keys={"prompt": 1.0},
        max_text_tokens=r2v.DEFAULT_MAX_TEXT_TOKENS,
        _reference_client=object(),
    )
    for name, value in {**defaults, **attributes}.items():
        setattr(reader, name, value)
    return reader


def test_parse_picture_uris() -> None:
    assert r2v.parse_picture_uris(json.dumps([["a", "b"], ["c"]])) == [["a", "b"], ["c"]]
    assert r2v.parse_picture_uris("[]") == []
    for bad in (None, "{}", json.dumps([[]]), json.dumps([[""]])):
        with pytest.raises(ValueError):
            r2v.parse_picture_uris(bad)


def test_renumber_follows_the_reference_order_in_one_pass() -> None:
    prompt = "<Subject 1> from <Picture 1>; <Picture 2> worn; scene <Picture 3>, again <Picture 1>."
    # Position 0 holds original picture 3, position 1 original 1, position 2 original 2.
    assert r2v.renumber_picture_tags(prompt, [2, 0, 1]) == (
        "<Subject 1> from <Picture 2>; <Picture 3> worn; scene <Picture 1>, again <Picture 2>."
    )
    with pytest.raises(ValueError, match="<Picture 3>"):
        r2v.renumber_picture_tags(prompt, [1, 0])


def test_renumbered_row_rewrites_only_caption_columns() -> None:
    row = {"prompt": "<Picture 1> meets <Picture 2>.", "clip_url": "s3://b/<Picture 1>.mp4"}
    renumbered = _reader()._renumbered_row(row, [1, 0])
    assert renumbered == {"prompt": "<Picture 2> meets <Picture 1>.", "clip_url": "s3://b/<Picture 1>.mp4"}
    assert row["prompt"] == "<Picture 1> meets <Picture 2>."


def test_reference_order_shuffles_only_with_its_probability() -> None:
    random.seed(0)
    assert all(r2v.sample_reference_order(4, 0.0) == [0, 1, 2, 3] for _ in range(20))
    assert r2v.sample_reference_order(1, 1.0) == [0]
    shuffled = [r2v.sample_reference_order(4, 1.0) for _ in range(20)]
    assert all(sorted(order) == [0, 1, 2, 3] and order != [0, 1, 2, 3] for order in shuffled)


@pytest.mark.parametrize(
    ("size", "expected_hw"),
    [((768, 1024), (704, 544)), ((1600, 900), (448, 832)), ((300, 200), (192, 288))],
)
def test_reference_images_are_capped_but_never_upscaled(tmp_path: Path, size: tuple[int, int], expected_hw) -> None:
    path = tmp_path / "ref.png"
    path.write_bytes(_png(size, (255, 0, 0)))
    for source in (str(path), path.read_bytes()):
        clip, image_size = r2v.load_reference_image(source)
        assert clip.dtype == torch.uint8 and tuple(clip.shape) == (3, 1, *expected_hw)
        assert image_size.tolist() == [float(v) for v in (*expected_hw, *expected_hw)]
        assert clip[:, 0, 0, 0].tolist() == [255, 0, 0]


def test_references_are_downloaded_in_picture_order(monkeypatch: pytest.MonkeyPatch) -> None:
    images = {"s3://b/1.png": _png((64, 64), (255, 0, 0)), "s3://b/2.png": _png((64, 32), (0, 0, 255))}
    monkeypatch.setattr(r2v, "download_from_s3", lambda client, uri: images.get(uri))
    reader = _reader()
    references = reader._load_references({"picture_uris_json": json.dumps([["s3://b/1.png"], ["s3://b/2.png"]])})
    assert [tuple(clip.shape) for clip, _ in references] == [(3, 1, 64, 64), (3, 1, 32, 64)]
    assert references[1][0][:, 0, 0, 0].tolist() == [0, 0, 255]
    assert reader._load_references({"picture_uris_json": "[]"}) == []
    # A failed download raises, so the base reader logs and skips the sample.
    with pytest.raises(OSError, match="s3://b/missing.png"):
        reader._load_references({"picture_uris_json": json.dumps([["s3://b/missing.png"]])})
    with pytest.raises(ValueError, match="max_reference_images"):
        _reader(max_reference_images=1)._load_references(
            {"picture_uris_json": json.dumps([["s3://b/1.png"], ["s3://b/2.png"]])}
        )


def test_captions_are_truncated_at_the_r2v_limit() -> None:
    class _Processor:
        def tokenize_text(self, caption: str, is_video: bool, use_system_prompt: bool) -> list[int]:
            assert not is_video and not use_system_prompt
            return list(range(len(caption)))

    reader = _reader(_processor=_Processor())
    text_ids, caption = reader._tokenize_caption("x" * 7000)
    assert len(text_ids) == r2v.DEFAULT_MAX_TEXT_TOKENS == 6144 and caption == "x" * 7000
    assert len(reader._tokenize_caption("x" * 5000)[0]) == 5000


def test_snapshot_identity_is_pinned() -> None:
    r2v.check_snapshot_identity("s3://t.lance", 1, 10, expected_version=1, expected_num_rows=10)
    with pytest.raises(ValueError, match="version 2"):
        r2v.check_snapshot_identity("s3://t.lance", 2, 10, expected_version=1, expected_num_rows=10)
    with pytest.raises(ValueError, match="11 rows"):
        r2v.check_snapshot_identity("s3://t.lance", 1, 11, expected_version=1, expected_num_rows=10)


def test_reader_rejects_fps_noise_that_would_contradict_timecodes() -> None:
    with pytest.raises(ValueError, match="timecodes"):
        r2v.LanceSFTReferenceVideoDataset(expected_version=1, expected_num_rows=1, conditioning_fps_noise_std=0.1)


def test_first_frame_conditioning() -> None:
    assert r2v.first_frame_conditioning(0.0) == {0: 1.0}
    assert r2v.first_frame_conditioning(0.25) == {0: 0.75, 1: 0.25}
    assert r2v.first_frame_conditioning(1.0) == {1: 1.0}
    with pytest.raises(ValueError):
        r2v.first_frame_conditioning(1.5)


def _video_reader(num_video_frames: int) -> LanceSFTVideoDataset:
    reader = object.__new__(LanceSFTVideoDataset)
    reader.num_video_frames = num_video_frames
    reader.temporal_compression_factor = 4
    return reader


def test_full_span_covers_the_window_with_a_legal_frame_count() -> None:
    reader = _video_reader(369)
    # 10 s at 24 FPS: every frame fits, both endpoints included.
    frames, fps, interval = reader._full_span_sampling_plan(0, 240, 24.0)
    assert len(frames) == 241 and frames[0] == 0 and frames[-1] == 240 and fps == 24.0 and interval == 1.0
    # 20 s at 30 FPS: capped at 369 frames spread over the whole window.
    frames, fps, _ = reader._full_span_sampling_plan(10, 610, 30.0)
    assert len(frames) == 369 and (len(frames) - 1) % 4 == 0 and frames[0] == 10 and frames[-1] == 610
    assert len(set(frames)) == len(frames) and fps == pytest.approx(30.0 * 368 / 600)
    # 2 s at 60 FPS is downsampled to the 36 FPS ceiling rather than dropped.
    frames, fps, _ = reader._full_span_sampling_plan(0, 120, 60.0)
    assert len(frames) == 73 and fps <= 36.0
    assert reader._full_span_sampling_plan(5, 4, 24.0) is None
    assert reader._full_span_sampling_plan(0, 10, 0.0) is None


def test_unknown_sampling_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="temporal_sampling_mode"):
        LanceSFTVideoDataset(
            lance_uri="s3://t.lance",
            credential_path="unused",
            num_video_frames=121,
            resolution="480",
            temporal_sampling_mode="middle",
        )
