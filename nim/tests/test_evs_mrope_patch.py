# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EVS helper and V2 worker regressions for pruned-media positions."""

import numpy as np
import pytest

pytest.importorskip("vllm")
import torch  # noqa: E402

from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration  # noqa: E402
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange  # noqa: E402
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers  # noqa: E402
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache  # noqa: E402
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner  # noqa: E402
from vllm.v1.worker.gpu.mm.rope import RopeState  # noqa: E402
from vllm.v1.worker.gpu.model_states.mm_pruning import MultiModalPruner  # noqa: E402
from vllm.v1.worker.gpu.states import RequestState  # noqa: E402
from vllm.multimodal.video_prune.evs import recompute_mrope_positions  # noqa: E402


TEXT_TOKEN_ID = 1
TIMESTAMP_TOKEN_ID = 2
VISION_START_TOKEN_ID = 777
VISION_END_TOKEN_ID = 778
VIDEO_TOKEN_ID = 888
IMAGE_TOKEN_ID = 999


def _image_positions(
    rows: int,
    cols: int,
    metadata_channels: int = 4,
) -> torch.Tensor:
    num_tokens = rows * cols
    positions = torch.stack(
        [
            torch.zeros(num_tokens, dtype=torch.long),
            torch.arange(rows).view(-1, 1).expand(rows, cols).flatten(),
            torch.arange(cols).view(1, -1).expand(rows, cols).flatten(),
            torch.full((num_tokens,), max(rows, cols), dtype=torch.long),
        ]
    )
    if metadata_channels == 5:
        positions = torch.cat(
            [positions, torch.zeros(1, num_tokens, dtype=torch.long)]
        )
    return positions


def _initial_positions(length: int) -> torch.Tensor:
    return torch.arange(length).view(1, -1).expand(3, -1).clone()


def _image_position_slice(
    length: int,
    offset: int,
    width: int = 4,
) -> torch.Tensor:
    indices = torch.arange(offset, offset + length)
    return torch.stack(
        [
            torch.zeros_like(indices),
            indices // width,
            indices % width,
            torch.full_like(indices, width),
        ]
    )


def _video_positions(num_frames: int, tokens_per_frame: int = 4) -> torch.Tensor:
    frame_stride = 4 + tokens_per_frame
    block = torch.zeros(5, num_frames * frame_stride, dtype=torch.long)
    for frame_index in range(num_frames):
        offset = frame_index * frame_stride
        block[3, offset + 2] = 1
        for token in range(tokens_per_frame):
            column = offset + 3 + token
            block[4, column] = 1
            block[0, column] = frame_index
            block[1, column] = token // 2
            block[2, column] = token % 2
    return block


def _video_input_ids(num_frames: int, tokens_per_frame: int = 4) -> list[int]:
    input_ids = [TEXT_TOKEN_ID]
    for _ in range(num_frames):
        input_ids += [TIMESTAMP_TOKEN_ID, TIMESTAMP_TOKEN_ID, VISION_START_TOKEN_ID]
        input_ids += [VIDEO_TOKEN_ID] * tokens_per_frame
        input_ids += [VISION_END_TOKEN_ID]
    return input_ids + [TEXT_TOKEN_ID]


def _recompute(
    input_ids: list[int],
    multimodal_positions: list[torch.Tensor],
    num_computed_tokens: int,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    if positions is None:
        positions = _initial_positions(len(input_ids))
    return recompute_mrope_positions(
        input_ids=torch.tensor(input_ids),
        multimodal_positions=multimodal_positions,
        mrope_positions=positions,
        num_computed_tokens=num_computed_tokens,
        vision_start_token_id=VISION_START_TOKEN_ID,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
    )


def _single_image_input_ids(has_future_media: bool) -> list[int]:
    input_ids = [
        TEXT_TOKEN_ID,
        VISION_START_TOKEN_ID,
        *([IMAGE_TOKEN_ID] * 4),
        VISION_END_TOKEN_ID,
        TEXT_TOKEN_ID,
    ]
    if has_future_media:
        input_ids += [
            VISION_START_TOKEN_ID,
            *([IMAGE_TOKEN_ID] * 4),
            VISION_END_TOKEN_ID,
            TEXT_TOKEN_ID,
        ]
    return input_ids


@pytest.mark.parametrize(
    ("has_future_media", "expected_delta"),
    [(False, -2), (True, -6)],
    ids=["last-media", "future-media"],
)
@pytest.mark.parametrize("metadata_channels", [4, 5])
def test_chunk_starting_on_first_media_token_uses_preceding_marker(
    metadata_channels: int,
    has_future_media: bool,
    expected_delta: int,
):
    """Cover both the reported IndexError and its silent misrouting variant."""
    positions, delta = _recompute(
        _single_image_input_ids(has_future_media),
        [_image_positions(2, 2, metadata_channels)],
        num_computed_tokens=2,
    )

    expected = torch.tensor([[2, 2, 2, 2], [2, 2, 3, 3], [2, 3, 2, 3]])
    torch.testing.assert_close(positions[:, 2:6], expected)
    assert delta == expected_delta


@pytest.mark.parametrize("metadata_channels", [4, 5])
@pytest.mark.parametrize("num_computed_tokens", [0, 2])
def test_media_cursor_advances_between_items(
    metadata_channels: int,
    num_computed_tokens: int,
):
    first = _image_positions(2, 3, metadata_channels)
    second = _image_positions(2, 2, metadata_channels)
    input_ids = [
        TEXT_TOKEN_ID,
        VISION_START_TOKEN_ID,
        *([IMAGE_TOKEN_ID] * 6),
        VISION_END_TOKEN_ID,
        TEXT_TOKEN_ID,
        VISION_START_TOKEN_ID,
        *([IMAGE_TOKEN_ID] * 4),
        VISION_END_TOKEN_ID,
        TEXT_TOKEN_ID,
    ]

    positions, _ = _recompute(
        input_ids,
        [first, second],
        num_computed_tokens=num_computed_tokens,
    )

    torch.testing.assert_close(positions[:, 2:8], first[0:3] + 2)
    torch.testing.assert_close(positions[:, 11:15], second[0:3] + 8)


@pytest.mark.parametrize("metadata_channels", [4, 5])
def test_empty_position_tensors_are_skipped(metadata_channels: int):
    image = _image_positions(2, 2, metadata_channels)

    positions, delta = _recompute(
        _single_image_input_ids(has_future_media=False),
        [
            torch.zeros(metadata_channels, 0, dtype=torch.long),
            image,
            torch.zeros(metadata_channels, 0, dtype=torch.long),
        ],
        num_computed_tokens=0,
    )

    torch.testing.assert_close(positions[:, 2:6], image[0:3] + 2)
    assert delta == -2


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 8, 16, 64, 4096])
def test_chunked_prefill_converges_on_full_prefill(chunk_size: int):
    tokens_per_image = 8
    input_ids = [TEXT_TOKEN_ID] * 3
    media_ranges = []
    for _ in range(22):
        input_ids.append(VISION_START_TOKEN_ID)
        media_start = len(input_ids)
        input_ids += [IMAGE_TOKEN_ID] * tokens_per_image
        media_ranges.append((media_start, len(input_ids)))
        input_ids += [VISION_END_TOKEN_ID, TEXT_TOKEN_ID, TEXT_TOKEN_ID]
    input_ids += [TEXT_TOKEN_ID] * 5

    initial_positions = _initial_positions(len(input_ids))
    full_positions, _ = _recompute(
        input_ids,
        [_image_position_slice(tokens_per_image, 0) for _ in media_ranges],
        num_computed_tokens=0,
        positions=initial_positions,
    )

    chunked_positions = initial_positions
    for chunk_start in range(0, len(input_ids), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(input_ids))
        chunk_positions = []
        for media_start, media_end in media_ranges:
            overlap_start = max(chunk_start, media_start)
            overlap_end = min(chunk_end, media_end)
            if overlap_start < overlap_end:
                chunk_positions.append(
                    _image_position_slice(
                        overlap_end - overlap_start,
                        overlap_start - media_start,
                    )
                )

        chunked_positions, _ = _recompute(
            input_ids,
            chunk_positions,
            num_computed_tokens=chunk_start,
            positions=chunked_positions,
        )

    assert torch.equal(chunked_positions, full_positions)


def test_video_block_is_anchored_at_its_first_timestamp_token():
    input_ids = _video_input_ids(2)
    block = _video_positions(2)

    positions, _ = _recompute(input_ids, [block], num_computed_tokens=0)

    torch.testing.assert_close(positions[:, 1 : 1 + block.shape[1]], block[0:3] + 1)


def test_each_video_item_is_anchored_separately():
    input_ids = _video_input_ids(1) + _video_input_ids(1)[1:]
    first = _video_positions(1)
    second = _video_positions(1)

    positions, _ = _recompute(input_ids, [first, second], num_computed_tokens=0)

    torch.testing.assert_close(positions[:, 1 : 1 + first.shape[1]], first[0:3] + 1)
    second_start = 1 + first.shape[1] + 1
    torch.testing.assert_close(
        positions[:, second_start : second_start + second.shape[1]],
        second[0:3] + positions[-1, second_start - 1] + 1,
    )


@pytest.mark.parametrize("num_computed_tokens", [1, 2, 3])
def test_chunk_starting_inside_the_leading_timestamps(num_computed_tokens: int):
    input_ids = _video_input_ids(1)
    block = _video_positions(1)
    remaining = block[:, num_computed_tokens - 1 :]

    positions, _ = _recompute(input_ids, [remaining], num_computed_tokens)

    written = positions[
        :, num_computed_tokens : num_computed_tokens + remaining.shape[1]
    ]
    torch.testing.assert_close(written, remaining[0:3] + num_computed_tokens)


def test_returns_early_once_every_media_token_is_computed():
    input_ids = _single_image_input_ids(has_future_media=False)
    initial_positions = _initial_positions(len(input_ids))

    positions, delta = _recompute(
        input_ids,
        [_image_positions(2, 2)],
        num_computed_tokens=6,
        positions=initial_positions,
    )

    assert torch.equal(positions, initial_positions)
    assert delta == 0


def test_no_media_positions_passes_through():
    input_ids = _single_image_input_ids(has_future_media=False)
    initial_positions = _initial_positions(len(input_ids))

    positions, delta = _recompute(
        input_ids,
        [],
        num_computed_tokens=0,
        positions=initial_positions,
    )

    assert torch.equal(positions, initial_positions)
    assert delta == 0


def test_fresh_media_without_future_marker_fails_descriptively():
    input_ids = [TEXT_TOKEN_ID, IMAGE_TOKEN_ID, TEXT_TOKEN_ID]

    with pytest.raises(
        ValueError,
        match="No vision start token at or after the cursor",
    ):
        _recompute(
            input_ids,
            [_image_positions(1, 1)],
            num_computed_tokens=0,
        )


@pytest.mark.parametrize("leading_text", [1, 5], ids=["video-first", "text-first"])
def test_template_vision_start_before_a_video_is_not_an_anchor(leading_text: int):
    """transformers>=5.10 keeps the template's own marker in front of the video."""
    video = _video_input_ids(2)
    input_ids = [TEXT_TOKEN_ID] * leading_text + [VISION_START_TOKEN_ID]
    input_ids += video[1:-1] + [VISION_END_TOKEN_ID, TEXT_TOKEN_ID]
    block = _video_positions(2)
    start = leading_text + 1

    positions, _ = _recompute(input_ids, [block], num_computed_tokens=0)

    torch.testing.assert_close(
        positions[:, start : start + block.shape[1]], block[0:3] + start
    )


def test_pruned_prompt_anchors_on_the_populated_frame_slot():
    """Pruned prompts keep every media token in the first frame slot."""
    input_ids = [TEXT_TOKEN_ID, VISION_START_TOKEN_ID]
    input_ids += [TIMESTAMP_TOKEN_ID, TIMESTAMP_TOKEN_ID, VISION_START_TOKEN_ID]
    input_ids += [VIDEO_TOKEN_ID] * 12 + [VISION_END_TOKEN_ID]
    input_ids += [TIMESTAMP_TOKEN_ID, TIMESTAMP_TOKEN_ID, VISION_START_TOKEN_ID, VISION_END_TOKEN_ID] * 2
    input_ids += [VISION_END_TOKEN_ID, TEXT_TOKEN_ID]
    block = _video_positions(3)

    positions, _ = _recompute(input_ids, [block], num_computed_tokens=0)

    torch.testing.assert_close(positions[:, 2 : 2 + block.shape[1]], block[0:3] + 2)


class PositionModel(torch.nn.Module):
    """Use Qwen's real position implementation without loading model weights."""

    def recompute_mrope_positions(self, **kwargs):
        return Qwen3VLForConditionalGeneration._recompute_mrope_positions(
            **kwargs,
            vision_start_token_id=VISION_START_TOKEN_ID,
            image_token_id=IMAGE_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
        )


@pytest.fixture
def cuda_device():
    with torch.device("cuda"):
        yield torch.device("cuda")


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 8, 9, 16, 64, 4096])
@pytest.mark.parametrize("media", ["video", "two-videos", "images", "video-at-zero"])
@pytest.mark.parametrize("cached_tokens", [0, 11])
@pytest.mark.parametrize("embedding_width", [8, 32], ids=["plain", "deepstack"])
def test_v2_media_positions_are_independent_of_chunk_size(
    chunk_size, media, cached_tokens, embedding_width, cuda_device
):
    ids = _video_input_ids(8)
    metadata = [_video_positions(8).T]
    offsets = [1]
    if media == "two-videos":
        ids = _video_input_ids(4)
        offsets = [1, len(ids)]
        ids += _video_input_ids(4)[1:]
        metadata = [_video_positions(4).T, _video_positions(4).T]
    elif media == "images":
        ids = [TEXT_TOKEN_ID, VISION_START_TOKEN_ID] + [IMAGE_TOKEN_ID] * 4
        ids += [VISION_END_TOKEN_ID, TEXT_TOKEN_ID, VISION_START_TOKEN_ID]
        ids += [IMAGE_TOKEN_ID] * 4 + [VISION_END_TOKEN_ID, TEXT_TOKEN_ID]
        metadata = [_image_positions(2, 2, 5).T] * 2
        offsets = [2, 9]
    elif media == "video-at-zero":
        ids = ids[1:]
        offsets = [0]
    length = len(ids)
    encoded = [
        torch.cat([
            torch.arange(m.shape[0] * embedding_width).reshape(-1, embedding_width),
            m,
        ], dim=1).bfloat16()
        for m in metadata
    ]
    device = cuda_device
    model = PositionModel()
    reference_ids = ids if offsets[0] else [TEXT_TOKEN_ID] + ids
    initial = _initial_positions(len(reference_ids)) - int(offsets[0] == 0)
    _, expected, expected_delta = model.recompute_mrope_positions(
        input_ids=torch.tensor(reference_ids), multimodal_embeddings=encoded,
        mrope_positions=initial, num_computed_tokens=0,
    )
    if offsets[0] == 0:
        expected = expected[:, 1:]
        expected_delta += 1
    states = RequestState(1, length, length, 7, 151936, device)
    states.add_request("video", length, ids, cached_tokens, 0)
    states.apply_staged_writes()
    rope = RopeState(3, 1, length, length, device)
    seeded = _initial_positions(length)
    seeded[:, :cached_tokens] = expected[:, :cached_tokens]
    for dim in range(3):
        rope.prefill_positions.stage_write(dim, 0, seeded[dim].tolist())
    rope.apply_staged_writes()
    cache = EncoderCache()
    cache.add_request("video", [
        MultiModalFeatureSpec(
            data=None,
            modality="image" if media == "images" else "video",
            identifier=f"media-{i}",
            mm_position=PlaceholderRange(offset=offset, length=m.shape[0]),
        )
        for i, (offset, m) in enumerate(zip(offsets, metadata))
    ])
    cache.encoder_outputs.update({f"media-{i}": e for i, e in enumerate(encoded)})
    encoder = EncoderRunner(model, length, 8, cache, torch.bfloat16, device)
    pruner = MultiModalPruner(model, rope, cache, 8)
    buffers = InputBuffers(1, length, device)
    for start in range(cached_tokens, length, chunk_size):
        scheduled = min(chunk_size, length - start)
        batch = InputBatch.make_dummy(1, scheduled, buffers)
        batch.req_ids = ["video"]
        batch.prefill_len_np[:] = length
        batch.num_computed_prefill_tokens_np[:] = start
        batch.num_computed_tokens_np[:] = start
        gathered, _ = encoder.gather_mm_embeddings(
            batch.req_ids, scheduled, batch.num_scheduled_tokens,
            batch.query_start_loc_np, batch.prefill_len_np,
            np.array([start], dtype=np.int32),
        )
        if gathered:
            cleaned = pruner.recompute(gathered, batch, states)
            for actual_embeds, original in zip(cleaned, gathered):
                torch.testing.assert_close(actual_embeds, original[:, :-5])
            rope.apply_staged_writes()
    actual = rope.read_prefill_positions(0, length).long()
    torch.testing.assert_close(actual, expected)
    assert int(rope.prefill_delta.np[0]) == expected_delta
