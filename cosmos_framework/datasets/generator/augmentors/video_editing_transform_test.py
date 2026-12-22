# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import io
import json
import pickle

import pytest
import torch
from PIL import Image

from cosmos_framework.data.decoders.torchcodec_video import VideoMetadata
from cosmos_framework.data.generator.conditioning.batch_normalization import (
    normalize_vision_batch_inplace,
)
from cosmos_framework.data.generator.conditioning.sensor_encoder import normalize_uint8_item
from cosmos_framework.datasets.generator.augmentors import video_editing_transform as module
from cosmos_framework.datasets.generator.augmentors.video_editing_transform import (
    PairedVideoEditingToTrainingFormat,
    SelectAddRemoveVideoEditingCaption,
    aligned_frame_indices,
    parse_video_editing_conversation,
    parse_video_editing_conversation_with_references,
    valid_video_frame_count,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _conversation(instruction: str = "Remove the car", reference_keys: tuple[str, ...] = ()) -> str:
    return json.dumps(
        [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": "video_0.mp4"},
                        *[{"type": "image", "image": key} for key in reference_keys],
                        {"type": "text", "text": instruction},
                    ],
                },
                {"role": "assistant", "content": [{"type": "video", "video": "video_1.mp4"}]},
            ]
        ]
    )


def test_parse_video_editing_conversation() -> None:
    assert parse_video_editing_conversation(_conversation()) == (
        "video_0.mp4",
        "video_1.mp4",
        "Remove the car",
    )


def _caption_augmentation() -> dict[str, dict[str, str]]:
    return {
        "add": {
            "original": "Add original",
            "short": "Add short",
            "medium": "Add medium",
            "long": "Add long",
        },
        "remove": {
            "original": "Remove original",
            "short": "Remove short",
            "medium": "Remove medium",
            "long": "Remove long",
        },
    }


def test_add_caption_selection_reverses_source_and_target_videos() -> None:
    transform = SelectAddRemoveVideoEditingCaption(
        add_probability=1.0,
        caption_variant_probabilities={"original": 0.0, "short": 0.0, "medium": 0.0, "long": 1.0},
    )
    sample = {
        "__key__": "add-row",
        "media": {"source_video": b"object-present", "edited_video": b"object-removed"},
        "caption_augmentation": json.dumps(_caption_augmentation()),
    }

    result = transform(sample)

    assert result is sample
    assert parse_video_editing_conversation(result["texts"]) == ("edited_video", "source_video", "Add long")
    assert result["selected_edit_direction"] == "add"
    assert result["selected_caption_variant"] == "long"


def test_remove_caption_selection_preserves_source_and_target_videos() -> None:
    transform = SelectAddRemoveVideoEditingCaption(
        add_probability=0.0,
        caption_variant_probabilities={"original": 1.0, "short": 0.0, "medium": 0.0, "long": 0.0},
    )
    sample = {
        "__key__": "remove-row",
        "media": {"source_video": b"object-present", "edited_video": b"object-removed"},
        "caption_augmentation": json.dumps(_caption_augmentation()).encode(),
    }

    result = transform(sample)

    assert result is sample
    assert parse_video_editing_conversation(result["texts"]) == (
        "source_video",
        "edited_video",
        "Remove original",
    )
    assert result["selected_edit_direction"] == "remove"
    assert result["selected_caption_variant"] == "original"


@pytest.mark.parametrize(
    "probabilities",
    (
        {"original": 0.1, "short": 0.1, "medium": 0.1},
        {"original": 0.1, "short": 0.1, "medium": 0.1, "long": 0.6},
        {"original": -0.1, "short": 0.1, "medium": 0.1, "long": 0.9},
    ),
)
def test_caption_selection_rejects_invalid_probabilities(probabilities: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="probabilit"):
        SelectAddRemoveVideoEditingCaption(caption_variant_probabilities=probabilities)


def test_caption_selection_rejects_incomplete_payload() -> None:
    transform = SelectAddRemoveVideoEditingCaption()

    assert transform({"__key__": "bad-row", "caption_augmentation": '{"add": {}}'}) is None


def _jpeg_bytes(width: int = 40, height: int = 20) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(stream, format="JPEG")
    return stream.getvalue()


def test_parse_video_editing_conversation_with_reference_images() -> None:
    payload = _conversation(
        "change the white lab coat to a blue denim jacket",
        reference_keys=("image_0.jpg", "image_1.png"),
    )
    assert parse_video_editing_conversation_with_references(payload) == (
        "video_0.mp4",
        "video_1.mp4",
        ["image_0.jpg", "image_1.png"],
        "change the white lab coat to a blue denim jacket",
    )
    # Keep the legacy parser compatible with callers that do not need references.
    assert parse_video_editing_conversation(payload) == (
        "video_0.mp4",
        "video_1.mp4",
        "change the white lab coat to a blue denim jacket",
    )


def test_transform_inserts_reference_image_before_target(monkeypatch: pytest.MonkeyPatch) -> None:
    transform = PairedVideoEditingToTrainingFormat(
        max_pixels=32 * 32,
        padding_divisor=16,
        min_reference_image_side=16,
    )
    source = torch.zeros((3, 5, 16, 32))
    target = torch.ones((3, 5, 16, 32))
    metadata = VideoMetadata(num_frames=5, average_fps=16.0, height=16, width=32)
    monkeypatch.setattr(transform, "_decode_pair", lambda *_: (source, target, metadata, 32, 16))
    media = {
        "video_0.mp4": b"source",
        "image_0.jpg": _jpeg_bytes(),
        "video_1.mp4": b"target",
    }

    result = transform(
        {
            "__key__": "goku-bigfacing-reference_swap-799d0f920fa52ad6ef5a0bf8",
            "texts": _conversation(
                "change the white lab coat to a blue denim jacket",
                reference_keys=("image_0.jpg",),
            ),
            "media": pickle.dumps(media),
        }
    )

    assert result is not None
    assert len(result["video"]) == 3
    assert result["video"][0] is source
    assert result["video"][1].shape[0:2] == (3, 1)
    assert result["video"][1].dtype == torch.uint8
    assert result["video"][2] is target
    assert len(result["image_size"]) == 3
    assert result["sequence_plan"].share_vision_temporal_positions is False
    assert result["sequence_plan"].vision_temporal_position_groups == [0, None, 0]


@pytest.mark.parametrize("mean,std", [(0.5, 0.5), (0.4, 0.3)])
def test_video_editing_pixel_storage_and_model_normalization(
    monkeypatch: pytest.MonkeyPatch, mean: float, std: float
) -> None:
    transform = PairedVideoEditingToTrainingFormat(
        max_num_frames=5,
        max_pixels=32 * 48,
        padding_divisor=16,
        min_reference_image_side=16,
        mean=mean,
        std=std,
        target_first_frame_probability=1.0,
    )
    metadata = VideoMetadata(num_frames=5, average_fps=16.0, height=48, width=64)
    generator = torch.Generator().manual_seed(42)
    frames = {
        key: torch.randint(0, 256, (5, 3, 48, 64), generator=generator, dtype=torch.uint8)
        for key in (b"source", b"target")
    }  # Each value: [T,C,H,W]
    monkeypatch.setattr(module, "probe_video", lambda *_args, **_kwargs: metadata)

    def decode(payload: bytes, indices: list[int], **kwargs: object) -> tuple[torch.Tensor, VideoMetadata]:
        return frames[payload][indices], metadata  # [T,C,H,W]

    monkeypatch.setattr(module, "decode_frames_tchw_uint8", decode)
    result = transform(
        {
            "texts": _conversation(reference_keys=("image_0.jpg",)),
            "media": {"video_0.mp4": b"source", "video_1.mp4": b"target", "image_0.jpg": _jpeg_bytes()},
        }
    )
    assert result is not None
    assert result["sequence_plan"].condition_frame_indexes_vision == [0]
    expected_dtype = torch.uint8 if (mean, std) == (0.5, 0.5) else torch.float32
    assert all(item.dtype == expected_dtype for item in result["video"])
    for index, key in ((0, b"source"), (-1, b"target")):
        item = result["video"][index]  # [C,T,H,W]
        resized = torch.nn.functional.interpolate(
            frames[key].float(), size=item.shape[-2:], mode="bilinear", align_corners=False
        )  # [T,C,H,W]
        reference = ((resized / 255.0 - mean) / std).permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,H,W]
        if expected_dtype == torch.uint8:
            assert item.numel() * item.element_size() * 4 == reference.numel() * reference.element_size()
        # Exercise the actual model handoff and VAE normalization, with CPU as the test device.
        batch = {"vision": [[item]], "sample_is_image": [False]}
        normalize_vision_batch_inplace(
            batch, video_key="video", tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32}
        )
        prepared = batch["video"][0]  # [1,C,T,H,W]
        torch.testing.assert_close(prepared.squeeze(0), item, atol=0, rtol=0)  # [C,T,H,W]
        actual = (
            normalize_uint8_item(prepared, {"device": "cpu", "dtype": torch.float32})
            if expected_dtype == torch.uint8
            else prepared
        )  # [1,C,T,H,W]
        tolerance = 1 / 255 + 1e-6 if expected_dtype == torch.uint8 else 0
        torch.testing.assert_close(actual, reference, atol=tolerance, rtol=0)
        normalize_vision_batch_inplace(
            batch, video_key="video", tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32}
        )
        assert batch["video"][0] is prepared


def test_transform_rejects_small_reference_image(monkeypatch: pytest.MonkeyPatch) -> None:
    transform = PairedVideoEditingToTrainingFormat(min_reference_image_side=128)
    source = torch.zeros((3, 5, 256, 256))
    target = torch.ones((3, 5, 256, 256))
    metadata = VideoMetadata(num_frames=5, average_fps=16.0, height=256, width=256)
    monkeypatch.setattr(transform, "_decode_pair", lambda *_: (source, target, metadata, 256, 256))

    result = transform(
        {
            "__key__": "small-reference",
            "texts": _conversation("replace the object", reference_keys=("image_0.jpg",)),
            "media": pickle.dumps(
                {
                    "video_0.mp4": b"source",
                    "image_0.jpg": _jpeg_bytes(width=64, height=256),
                    "video_1.mp4": b"target",
                }
            ),
        }
    )

    assert result is None


@pytest.mark.parametrize(("available", "maximum", "expected"), [(100, 93, 93), (92, 93, 89), (4, 93, 1)])
def test_valid_video_frame_count(available: int, maximum: int, expected: int) -> None:
    assert valid_video_frame_count(available, maximum) == expected


def test_aligned_frame_indices_uses_shared_timeline() -> None:
    metadata = VideoMetadata(num_frames=120, average_fps=24.0, height=64, width=96)
    assert aligned_frame_indices(metadata, target_fps=16.0, num_frames=5) == [0, 2, 3, 4, 6]


def test_pair_validation_allows_one_target_frame_of_duration_rounding() -> None:
    transform = PairedVideoEditingToTrainingFormat(target_fps=16.0)
    source = VideoMetadata(num_frames=160, average_fps=16.0, height=64, width=96)
    within_one_frame = VideoMetadata(num_frames=159, average_fps=16.0, height=64, width=96)

    common_duration, _, _ = transform._validate_pair(source, within_one_frame)

    assert common_duration == pytest.approx(159 / 16)


def test_native_camera_fps_policy_keeps_full_clip_and_does_not_leak_between_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transform = PairedVideoEditingToTrainingFormat(
        target_fps=16.0, max_num_frames=161, native_fps_frame_limits={24.0: 241}, resolution_hw=(16, 32)
    )
    selected: list[list[int]] = []
    probed: list[bytes] = []

    def probe(payload: bytes, *, include_dimensions: bool, num_threads: int) -> VideoMetadata:
        assert include_dimensions
        probed.append(payload)
        return metadata

    def decode(payload: bytes, indices: list[int], **kwargs: object) -> tuple[torch.Tensor, VideoMetadata]:
        selected.append(indices)
        # The last-frame marker catches temporal prefix truncation.
        frames = torch.zeros((len(indices), 3, 16, 32), dtype=torch.uint8)
        frames[:, 0, 0, 0] = torch.tensor(indices, dtype=torch.uint8)
        return frames, metadata

    monkeypatch.setattr(module, "probe_video", probe)
    monkeypatch.setattr(module, "decode_frames_tchw_uint8", decode)
    for fps, frames, expected in [(24.0, 241, 241), (16.0, 161, 161), (24.0, 121, 121)]:
        metadata = VideoMetadata(num_frames=frames, average_fps=fps, height=16, width=32)
        probed.clear()
        result = transform({"texts": _conversation(), "media": {"video_0.mp4": b"source", "video_1.mp4": b"target"}})
        assert result is not None and result["fps"] == fps and result["num_frames"] == expected
        assert probed == [b"source", b"target"]
        assert selected[-1] == selected[-2] == list(range(expected))
        assert all(video.shape[1] == expected for video in result["video"])
        assert int(result["video"][-1][0, -1, 0, 0]) == expected - 1
        assert transform.target_fps == 16.0 and transform.max_num_frames == 161


def test_native_fps_policy_cannot_override_fixed_bernini_contract() -> None:
    with pytest.raises(ValueError, match="fixed Bernini"):
        PairedVideoEditingToTrainingFormat(
            max_num_frames=77, bernini_77f_source_sampling=True, native_fps_frame_limits={24.0: 241}
        )


def test_pair_validation_rejects_duration_difference_over_one_target_frame() -> None:
    transform = PairedVideoEditingToTrainingFormat(target_fps=16.0)
    source = VideoMetadata(num_frames=160, average_fps=16.0, height=64, width=96)
    misaligned = VideoMetadata(num_frames=158, average_fps=16.0, height=64, width=96)

    with pytest.raises(ValueError, match="duration_mismatch"):
        transform._validate_pair(source, misaligned)


def test_parse_rejects_empty_instruction() -> None:
    with pytest.raises(ValueError, match="instruction is empty"):
        parse_video_editing_conversation(_conversation(""))


@pytest.mark.parametrize(
    ("source_frames", "target_frames", "fps", "allowed"),
    [
        (80, 77, 16.0, True),
        (77, 77, 16.0, True),
        (81, 77, 16.0, False),
        (77, 80, 16.0, False),
        (80, 77, 15.0, False),
        (78, 75, 16.0, False),
    ],
)
def test_bernini_source_tail_is_bounded_and_native_rate(
    source_frames: int, target_frames: int, fps: float, allowed: bool
) -> None:
    transform = PairedVideoEditingToTrainingFormat(max_num_frames=77, bernini_77f_source_sampling=True)
    source = VideoMetadata(num_frames=source_frames, average_fps=fps, height=64, width=96)
    target = VideoMetadata(num_frames=target_frames, average_fps=fps, height=64, width=96)
    if allowed:
        duration, _, _ = transform._validate_pair(source, target)
        assert duration == pytest.approx(77 / 16)
        assert aligned_frame_indices(source, 16.0, 77) == list(range(77))
        assert aligned_frame_indices(target, 16.0, 77) == list(range(77))
    else:
        with pytest.raises(ValueError, match="bernini_77f_pair"):
            transform._validate_pair(source, target)


def test_source_tail_remains_strict_without_explicit_opt_in() -> None:
    source = VideoMetadata(num_frames=80, average_fps=16.0, height=64, width=96)
    target = VideoMetadata(num_frames=77, average_fps=16.0, height=64, width=96)
    with pytest.raises(ValueError, match="duration_mismatch"):
        PairedVideoEditingToTrainingFormat(max_num_frames=77)._validate_pair(source, target)


@pytest.mark.parametrize(("maximum", "fps"), [(93, 16.0), (77, 15.0)])
def test_bernini_sampling_requires_its_native_target(maximum: int, fps: float) -> None:
    with pytest.raises(ValueError, match="Bernini source sampling"):
        PairedVideoEditingToTrainingFormat(max_num_frames=maximum, target_fps=fps, bernini_77f_source_sampling=True)


def test_bernini_indices_match_generation_before_truncation() -> None:
    indices = PairedVideoEditingToTrainingFormat._bernini_source_frame_indices(80)
    assert len(indices) == 77
    assert indices == torch.linspace(0, 79, 81).round().long().tolist()[:77]
    assert indices != list(range(77))
    assert indices[0] == 0
    assert indices[-1] == 75
    assert len(set(indices)) == 76
    assert PairedVideoEditingToTrainingFormat._bernini_source_frame_indices(77) == list(range(77))


@pytest.mark.parametrize("fps", [16.0, 16.0000005, 15.9999995])
@pytest.mark.parametrize("source_frames", [77, 80])
def test_bernini_decode_keeps_both_videos_at_77_frames_despite_fps_rounding(
    monkeypatch: pytest.MonkeyPatch, fps: float, source_frames: int
) -> None:
    from cosmos_framework.datasets.generator.augmentors import (
        video_editing_transform as module,
    )

    transform = PairedVideoEditingToTrainingFormat(max_num_frames=77, bernini_77f_source_sampling=True)
    source_metadata = VideoMetadata(num_frames=source_frames, average_fps=fps, height=64, width=96)
    target_metadata = VideoMetadata(num_frames=77, average_fps=fps, height=64, width=96)
    monkeypatch.setattr(
        module, "probe_video", lambda payload, **_: source_metadata if payload == b"source" else target_metadata
    )
    selected: dict[bytes, list[int]] = {}

    def decode(payload: bytes, indices: list[int], **kwargs: object) -> tuple[torch.Tensor, VideoMetadata]:
        selected[payload] = indices
        return torch.zeros((len(indices), 3, 64, 96), dtype=torch.uint8), target_metadata

    monkeypatch.setattr(module, "decode_frames_tchw_uint8", decode)
    source, target, _, _, _ = transform._decode_pair(b"source", b"target")
    assert source.shape[1] == target.shape[1] == 77
    assert selected[b"target"] == list(range(77))
    assert selected[b"source"] == transform._bernini_source_frame_indices(source_frames)


@pytest.mark.L0
@pytest.mark.parametrize("source_frames", [77, 80, 120])
@pytest.mark.parametrize("source_fps", [16.208860108952617, 30.0])
def test_distilled_av_prefix_matches_generator_without_source_fps_resampling(
    monkeypatch: pytest.MonkeyPatch, source_frames: int, source_fps: float
) -> None:
    from cosmos_framework.datasets.generator.augmentors import (
        video_editing_transform as module,
    )

    transform = PairedVideoEditingToTrainingFormat(
        max_num_frames=77, max_pixels=64 * 96, bernini_distilled_77f_prefix_sampling=True
    )
    source_meta = VideoMetadata(num_frames=source_frames, average_fps=source_fps, height=64, width=96)
    target_meta = VideoMetadata(num_frames=77, average_fps=16.0, height=64, width=96)
    monkeypatch.setattr(
        module, "probe_video", lambda payload, **_: source_meta if payload == b"source" else target_meta
    )
    selected: dict[bytes, list[int]] = {}

    def decode(payload: bytes, indices: list[int], **kwargs: object) -> tuple[torch.Tensor, VideoMetadata]:
        selected[payload] = indices
        return torch.zeros((len(indices), 3, 64, 96), dtype=torch.uint8), target_meta

    monkeypatch.setattr(module, "decode_frames_tchw_uint8", decode)
    source, target, _, _, _ = transform._decode_pair(b"source", b"target")
    assert selected[b"source"] == selected[b"target"] == list(range(77))
    assert source.shape[1] == target.shape[1] == 77


@pytest.mark.L0
@pytest.mark.parametrize("source_frames,target_frames,target_fps", [(76, 77, 16.0), (80, 80, 16.0), (80, 77, 15.0)])
def test_distilled_av_prefix_keeps_strict_target_contract(
    source_frames: int, target_frames: int, target_fps: float
) -> None:
    transform = PairedVideoEditingToTrainingFormat(
        max_num_frames=77, max_pixels=64 * 96, bernini_distilled_77f_prefix_sampling=True
    )
    with pytest.raises(ValueError, match="bernini_distilled_prefix"):
        transform._validate_pair(
            VideoMetadata(num_frames=source_frames, average_fps=16.2, height=64, width=96),
            VideoMetadata(num_frames=target_frames, average_fps=target_fps, height=64, width=96),
        )


@pytest.mark.L0
def test_distilled_and_droid_sampling_modes_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        PairedVideoEditingToTrainingFormat(
            max_num_frames=77, bernini_77f_source_sampling=True, bernini_distilled_77f_prefix_sampling=True
        )


def test_fixed_grid_returns_the_grid_and_rejects_off_aspect_pairs() -> None:
    transform = PairedVideoEditingToTrainingFormat(target_fps=16.0, resolution_hw=(480, 832))
    hd = VideoMetadata(num_frames=81, average_fps=16.0, height=720, width=1280)
    _, width, height = transform._validate_pair(hd, hd)
    assert (height, width) == (480, 832)
    square = VideoMetadata(num_frames=81, average_fps=16.0, height=720, width=720)
    with pytest.raises(ValueError, match="aspect_ratio_off_grid"):
        transform._validate_pair(square, square)


def test_fixed_grid_decode_center_crops_both_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.datasets.generator.augmentors import video_editing_transform as module

    transform = PairedVideoEditingToTrainingFormat(target_fps=16.0, max_num_frames=5, resolution_hw=(36, 64))
    metadata = VideoMetadata(num_frames=5, average_fps=16.0, height=72, width=128)
    monkeypatch.setattr(module, "probe_video", lambda payload, **_: metadata)

    def decode(payload: bytes, indices: list[int], **kwargs: object) -> tuple[torch.Tensor, VideoMetadata]:
        return torch.full((len(indices), 3, 72, 128), 255 if payload == b"target" else 0, dtype=torch.uint8), metadata

    monkeypatch.setattr(module, "decode_frames_tchw_uint8", decode)
    source, target, _, width, height = transform._decode_pair(b"source", b"target")
    assert (height, width) == (36, 64)
    assert source.shape == target.shape == (3, 5, 36, 64)
    # mean/std 0.5 -> compact uint8 pixels (normalized on GPU, see _decode_pair)
    assert source.dtype == target.dtype == torch.uint8
    assert bool((source == 0).all()) and bool((target == 255).all())
