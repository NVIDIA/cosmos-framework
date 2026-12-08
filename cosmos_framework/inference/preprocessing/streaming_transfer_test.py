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

"""Request side of ``condition_stream_encode`` (``streaming_transfer``): the original's nodes on the moved functions
(``cosmos3/transfer_test.py`` :128-147 seed, :316-325 direct resize, :346-394 batch key, :405-448 control-only geometry,
:840-843 pixel ranges; ``cosmos3/inference_test.py`` :1225-1269 mixed samples) plus every refusal with the original's wording.
The frozen roots are forbidden while the functions run."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.inference.preprocessing import streaming_transfer
from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey
from cosmos_framework.inference.preprocessing.streaming_transfer import (
    StreamingTransferBatchKey,
    StreamingTransferInput,
    StreamingTransferMedia,
)
from cosmos_framework.testing.import_boundary import forbid_imports

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def _frozen_roots_forbidden() -> Any:
    with forbid_imports():
        yield


def _sample(**fields: Any) -> Any:
    """A built Transfer sample as the request side reads it (one pre-computed depth control, the streaming pins)."""
    base: dict[str, Any] = {
        "name": "sample",
        "output_dir": Path("/outputs/run"),
        "seed": 7,
        "resolution": "480",
        "transfer_hints": {TransferHintKey.DEPTH: SimpleNamespace(control_path=Path("depth.mp4"))},
        "multiview": None,
        "vision_path": None,
        "aspect_ratio": None,
        "max_frames": 5000,
        "fps": 24,
        "num_steps": 35,
        "shift": 5.0,
        "normalize_cfg": False,
        "guidance": 1.0,
        "show_control_condition": False,
        "show_input": False,
        "autoregressive": True,
        "num_first_chunk_conditional_frames": 0,
        "control_guidance": 1.0,
        "share_vision_temporal_positions": True,
        "emphasize_control_in_prompt": False,
    }
    return SimpleNamespace(**{**base, **fields})


def _settings(**fields: Any) -> Any:
    base: dict[str, Any] = {
        "causal_training_strategy": "teacher_forcing",
        "simulation_mode": None,
        "video_temporal_causal": True,
        "teacher_forcing_frames_per_chunk": 1,
        "tokenizer": SimpleNamespace(temporal_compression_factor=4),
    }
    return SimpleNamespace(**{**base, **fields})


_PORT = SimpleNamespace(input_caption_key="caption")


def _media(total_frames: int = 9, *, input_frames: torch.Tensor | None = None) -> StreamingTransferMedia:
    return StreamingTransferMedia(
        hint_key=TransferHintKey.DEPTH,
        control_frames=torch.zeros(3, total_frames, 4, 6, dtype=torch.uint8),  # [3,T,H,W]
        input_frames=input_frames,
        total_frames=total_frames,
        height=4,
        width=6,
        output_fps=29.97,
        original_hw=(1080, 1920),
    )


def _prepared(**fields: Any) -> StreamingTransferInput:
    base: dict[str, Any] = {
        "sample_args": _sample(),
        "hint_key": TransferHintKey.DEPTH,
        "control_frames": torch.zeros(3, 9, 4, 6, dtype=torch.uint8),  # [3,T,H,W]
        "input_frames": None,
        "prompt": "prompt",
        "negative_prompt": None,
        "total_frames": 9,
        "height": 4,
        "width": 6,
        "output_fps": 30.0,
        "original_hw": (4, 6),
        "seed": 7,
    }
    return StreamingTransferInput(**{**base, **fields})


# --- seed (transfer_test.py:128-147) --------------------------------------------------------------------------------------


def test_streaming_transfer_seed_is_stable_per_sample_identity() -> None:
    """Seedless samples resolve identically on independently prepared ranks."""
    rank_0_sample = SimpleNamespace(seed=None, name="sample-7", output_dir=Path("/outputs/run"))
    rank_1_sample = SimpleNamespace(seed=None, name="sample-7", output_dir=Path("/outputs/run"))
    other_sample = SimpleNamespace(seed=None, name="sample-8", output_dir=Path("/outputs/run"))

    rank_0_seed = streaming_transfer.resolve_transfer_seed(rank_0_sample)
    rank_1_seed = streaming_transfer.resolve_transfer_seed(rank_1_sample)
    other_seed = streaming_transfer.resolve_transfer_seed(other_sample)

    assert rank_0_seed == rank_1_seed == 962391162
    assert other_seed != rank_0_seed
    assert 0 <= rank_0_seed <= 0x7FFFFFFF


def test_streaming_transfer_seed_preserves_explicit_value() -> None:
    sample_args = SimpleNamespace(seed=73, name="sample-7", output_dir=Path("/outputs/run"))

    assert streaming_transfer.resolve_transfer_seed(sample_args) == 73


# --- media stage and its refusals (transfer.py:1490-1556) -----------------------------------------------------------------


def test_direct_transfer_rejects_condition_streaming_before_legacy_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    read_media = Mock(side_effect=AssertionError("must fail before center cropping"))
    monkeypatch.setattr(streaming_transfer, "read_and_resize_media", read_media)
    sample = SimpleNamespace(transfer_resize_mode="direct_resize")
    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.streaming_transfer_batch_compatibility_key(sample)
    assert str(excinfo.value) == (
        "Direct Transfer resizing requires condition_stream_encode=false; "
        "the batched condition-streaming path uses legacy spatial preprocessing"
    )
    read_media.assert_not_called()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"resolution": None}, "resolution is required for transfer inference"),
        (
            {
                "transfer_hints": {
                    TransferHintKey.EDGE: SimpleNamespace(control_path=None),
                    TransferHintKey.DEPTH: SimpleNamespace(control_path=Path("depth.mp4")),
                }
            },
            "Streaming causal Transfer requires exactly one control hint; got "
            "[<TransferHintKey.EDGE: 'edge'>, <TransferHintKey.DEPTH: 'depth'>]",
        ),
        ({"transfer_hints": {}}, "Streaming causal Transfer requires exactly one control hint; got []"),
        (
            {"transfer_hints": {TransferHintKey.LIDAR: SimpleNamespace(control_path=Path("lidar.npz"))}},
            "condition_stream_encode does not support LiDAR Transfer inference",
        ),
        (
            {"transfer_hints": {TransferHintKey.WSM: SimpleNamespace(control_path=Path("wsm.mp4"))}},
            "Streaming causal Transfer does not support control hint 'wsm'",
        ),
        (
            {"transfer_hints": {TransferHintKey.EDGE: SimpleNamespace(control_path=None)}},
            "Streaming Transfer requires a control_path when vision_path is omitted",
        ),
    ],
    ids=["resolution", "two-hints", "no-hint", "lidar", "unsupported-hint", "no-media"],
)
def test_the_media_stage_refuses_what_the_original_refused_before_decoding(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], message: str
) -> None:
    read_media = Mock(side_effect=AssertionError("refused before any decode"))
    monkeypatch.setattr(streaming_transfer, "read_and_resize_media", read_media)
    monkeypatch.setattr(streaming_transfer, "load_transfer_control_frames", read_media)
    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.load_streaming_transfer_media(_sample(**fields))
    assert str(excinfo.value) == message
    read_media.assert_not_called()


def test_streaming_transfer_batch_key_uses_resolved_media_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scheduling uses the actual control shape plus every shared generation option."""
    input_frames = torch.zeros(3, 21, 4, 6, dtype=torch.uint8)  # [C,T,H,W]
    control_frames = torch.zeros(3, 17, 4, 6, dtype=torch.uint8)  # [C,T,H,W]
    read_media = Mock(return_value=(input_frames, 29.97, "4,3", (1080, 1920)))
    load_control = Mock(return_value=control_frames)
    monkeypatch.setattr(streaming_transfer, "read_and_resize_media", read_media)
    monkeypatch.setattr(streaming_transfer, "load_transfer_control_frames", load_control)
    depth = SimpleNamespace(control_path=Path("depth.mp4"))
    sample_args = SimpleNamespace(
        resolution="480",
        transfer_hints={TransferHintKey.DEPTH: depth},
        vision_path=Path("input.mp4"),
        aspect_ratio=None,
        max_frames=5000,
        fps=24,
        num_steps=35,
        shift=5.0,
        normalize_cfg=True,
        guidance=4.5,
        show_control_condition=True,
        show_input=False,
    )

    key = streaming_transfer.streaming_transfer_batch_compatibility_key(sample_args)

    assert key == StreamingTransferBatchKey(
        hint_key=TransferHintKey.DEPTH,
        total_frames=17,
        height=4,
        width=6,
        resolution="480",
        num_steps=35,
        shift=5.0,
        normalize_cfg=True,
        guidance=4.5,
        show_control_condition=True,
        show_input=False,
    )
    read_media.assert_called_once_with(
        Path("input.mp4"),
        resolution="480",
        aspect_ratio=None,
        max_frames=5000,
    )
    assert load_control.call_args.kwargs["aspect_ratio"] == "4,3"
    assert load_control.call_args.kwargs["input_frames"] is input_frames
    assert load_control.call_args.kwargs["transfer"] is depth


def test_the_media_stage_keeps_the_decoded_rate_and_the_source_size(monkeypatch: pytest.MonkeyPatch) -> None:
    input_frames = torch.zeros(3, 21, 4, 6, dtype=torch.uint8)  # [C,T,H,W]
    control_frames = torch.ones(3, 17, 4, 6, dtype=torch.uint8)  # [C,T,H,W]
    monkeypatch.setattr(
        streaming_transfer, "read_and_resize_media", Mock(return_value=(input_frames, 29.97, "4,3", (1080, 1920)))
    )
    monkeypatch.setattr(streaming_transfer, "load_transfer_control_frames", Mock(return_value=control_frames))

    media = streaming_transfer.load_streaming_transfer_media(_sample(vision_path=Path("input.mp4")))

    assert media.hint_key is TransferHintKey.DEPTH
    assert media.control_frames is control_frames and media.input_frames is input_frames
    assert (media.total_frames, media.height, media.width) == (17, 4, 6)
    assert media.output_fps == 29.97 and media.original_hw == (1080, 1920)


@pytest.mark.parametrize("requested_aspect", ("4,3", None))
def test_control_only_transfer_preserves_requested_geometry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, requested_aspect: str | None
) -> None:
    """Native control loading uses the recorded override or falls back to the source aspect; the rate is the request's."""
    from cosmos_framework.inference.preprocessing import control_media

    control_path = tmp_path / "control.mp4"
    control_path.write_bytes(b"control")
    read_aspects: list[str | None] = []

    def read_media(
        path: Path, *, resolution: str, aspect_ratio: str | None, max_frames: int
    ) -> tuple[torch.Tensor, float, str, tuple[int, int]]:  # returns frames: [C,T,H,W]
        assert path == control_path and resolution == "480" and max_frames == 1
        read_aspects.append(aspect_ratio)
        height, width = (544, 736) if aspect_ratio == "4,3" else (480, 832)
        frames = torch.zeros(3, 1, height, width, dtype=torch.uint8)  # [C,T,H,W]
        return frames, 30.0, "16,9", (720, 1280)

    monkeypatch.setattr(streaming_transfer, "read_and_resize_media", read_media)
    monkeypatch.setattr(control_media, "read_and_resize_media", read_media)
    sample_args = _sample(
        transfer_hints={TransferHintKey.DEPTH: SimpleNamespace(control_path=control_path, weight=1.0)},
        aspect_ratio=requested_aspect,
        max_frames=1,
        fps=30,
    )
    expected_hw = (544, 736) if requested_aspect == "4,3" else (480, 832)

    media = streaming_transfer.load_streaming_transfer_media(sample_args)

    assert (media.height, media.width) == expected_hw
    assert media.control_frames.shape[-2:] == expected_hw
    assert media.input_frames is None and media.original_hw == (720, 1280)
    assert media.output_fps == 30.0 and isinstance(media.output_fps, float)
    # the probe read follows the request; the control read follows the recorded override or the detected source aspect
    assert read_aspects == [requested_aspect, requested_aspect or "16,9"]


# --- scheduling (inference.py:3821-3841) ----------------------------------------------------------------------------------


def test_the_packer_key_separates_multiview_plain_and_transfer_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_key = Mock(return_value="key")
    monkeypatch.setattr(streaming_transfer, "streaming_transfer_batch_compatibility_key", resolve_key)
    transfer = _sample()
    assert streaming_transfer.streaming_transfer_batch_key(transfer) == (True, "key")
    resolve_key.assert_called_once_with(transfer)
    # a multiview sample is never streamed (its key keeps it alone), a plain sample needs no media
    assert streaming_transfer.streaming_transfer_batch_key(_sample(multiview=object())) is None
    assert streaming_transfer.streaming_transfer_batch_key(_sample(transfer_hints={})) == (False, None)
    assert resolve_key.call_count == 1


def test_mixed_transfer_and_plain_samples_are_refused_with_the_original_message() -> None:
    transfer, plain = _sample(name="transfer"), _sample(name="other", transfer_hints={})
    multiview_transfer = _sample(name="views", multiview=object())
    assert streaming_transfer.is_streaming_transfer_sample(transfer)
    assert not streaming_transfer.is_streaming_transfer_sample(plain)
    assert not streaming_transfer.is_streaming_transfer_sample(multiview_transfer)
    for mixed in ([transfer, plain], [plain, transfer], [transfer, multiview_transfer]):
        with pytest.raises(ValueError) as excinfo:
            streaming_transfer.refuse_mixed_transfer_samples(mixed)
        assert str(excinfo.value) == "condition_stream_encode cannot mix Transfer and non-Transfer samples"
    streaming_transfer.refuse_mixed_transfer_samples([transfer, _sample(name="second")])
    streaming_transfer.refuse_mixed_transfer_samples([plain, multiview_transfer])
    streaming_transfer.refuse_mixed_transfer_samples([])


# --- per-sample preparation (transfer.py:1585-1668) -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "settings", "message"),
    [
        ({"autoregressive": False}, {}, "condition_stream_encode requires autoregressive Transfer inference"),
        (
            {"num_first_chunk_conditional_frames": 1},
            {},
            "Streaming causal Transfer requires num_first_chunk_conditional_frames=0",
        ),
        ({"control_guidance": 2.0}, {}, "Streaming causal Transfer requires control_guidance=1.0"),
        (
            {"share_vision_temporal_positions": False},
            {},
            "Streaming causal Transfer requires share_vision_temporal_positions=true",
        ),
        (
            {},
            {"causal_training_strategy": "none"},
            "Autoregressive transfer requires a teacher-forcing or self-forcing causal checkpoint; got "
            "causal_training_strategy='none', simulation_mode=None, and video_temporal_causal=True.",
        ),
        (
            {},
            {"causal_training_strategy": "none", "simulation_mode": "self_forcing", "video_temporal_causal": False},
            "Autoregressive transfer requires a teacher-forcing or self-forcing causal checkpoint; got "
            "causal_training_strategy='none', simulation_mode='self_forcing', and video_temporal_causal=False.",
        ),
    ],
    ids=[
        "not-autoregressive",
        "first-chunk-frames",
        "control-guidance",
        "shared-positions",
        "exported-student",
        "sf-bidi",
    ],
)
def test_preparation_refuses_with_the_original_wording_before_any_decode(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], settings: dict[str, Any], message: str
) -> None:
    load_media = Mock(side_effect=AssertionError("refused before any decode"))
    monkeypatch.setattr(streaming_transfer, "load_streaming_transfer_media", load_media)
    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.prepare_streaming_transfer_input(_sample(**fields), _settings(**settings), _PORT)
    assert str(excinfo.value) == message
    load_media.assert_not_called()


@pytest.mark.parametrize(
    "settings",
    [
        {"causal_training_strategy": "teacher_forcing"},
        {"causal_training_strategy": "teacher_forcing_dcm"},
        {"causal_training_strategy": "none", "simulation_mode": "self_forcing"},
    ],
    ids=["teacher-forcing", "teacher-forcing-dcm", "self-forcing"],
)
def test_preparation_formats_the_prompt_once_and_keeps_the_frames_on_cpu(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any]
) -> None:
    input_frames = torch.arange(5, dtype=torch.uint8).view(1, 5, 1, 1).expand(3, 5, 4, 6)  # [3,T_input,H,W]
    media = _media(9, input_frames=input_frames)
    monkeypatch.setattr(streaming_transfer, "load_streaming_transfer_media", Mock(return_value=media))
    prompt_data = Mock(return_value={"caption": ["formatted prompt"], "neg_caption": ["formatted negative"]})
    monkeypatch.setattr(streaming_transfer, "_get_prompt_sample_data", prompt_data)
    warnings: list[str] = []
    monkeypatch.setattr(streaming_transfer.log, "warning", warnings.append)
    prompt_sample = SimpleNamespace(name="prompt-sample")
    sample_args = _sample(seed=None, name="sample-7", model_copy=Mock(return_value=prompt_sample))

    prepared = streaming_transfer.prepare_streaming_transfer_input(sample_args, _settings(**settings), _PORT)

    # transfer.py:1640-1649: the prompt sample carries the clip's length and rate and is not autoregressive
    sample_args.model_copy.assert_called_once_with(update={"num_frames": 9, "fps": 30, "autoregressive": False})
    prompt_data.assert_called_once_with(prompt_sample, _PORT, h=4, w=6, device="cpu")
    assert prepared.prompt == "formatted prompt" and prepared.negative_prompt == "formatted negative"
    assert prepared.sample_args is sample_args and prepared.hint_key is TransferHintKey.DEPTH
    assert prepared.control_frames is media.control_frames and prepared.control_frames.dtype == torch.uint8
    assert (prepared.total_frames, prepared.height, prepared.width) == (9, 4, 6)
    assert prepared.output_fps == 29.97 and prepared.original_hw == (1080, 1920)
    assert prepared.seed == 962391162  # the per-identity fallback (seed=None)
    # the input clip is padded to the control length for show_input (transfer.py:1627-1628)
    assert prepared.input_frames is not None and prepared.input_frames.shape == (3, 9, 4, 6)
    assert torch.equal(prepared.input_frames[:, :5], input_frames)
    assert warnings == []  # 3 latent frames: inside the trained horizon


def test_preparation_appends_the_emphasis_sentence_and_defaults_the_negative_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(streaming_transfer, "load_streaming_transfer_media", Mock(return_value=_media(9)))
    monkeypatch.setattr(streaming_transfer, "_get_prompt_sample_data", Mock(return_value={"caption": ["A road. "]}))
    sample_args = _sample(emphasize_control_in_prompt=True, model_copy=Mock(return_value=SimpleNamespace()))

    prepared = streaming_transfer.prepare_streaming_transfer_input(sample_args, _settings(), _PORT)

    assert prepared.prompt == (
        "A road. Follow the depth control video precisely: shape, contour, silhouette, position, and motion of every "
        "visible structure must align with the depth signal at every frame."
    )
    assert prepared.negative_prompt is None and prepared.input_frames is None and prepared.seed == 7


@pytest.mark.parametrize(
    ("chunk_size", "total_frames", "limit"), [(1, 205, 51), (4, 605, 151)], ids=["framewise", "chunkwise"]
)
def test_preparation_warns_past_the_trained_horizon(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int, total_frames: int, limit: int
) -> None:
    monkeypatch.setattr(streaming_transfer, "load_streaming_transfer_media", Mock(return_value=_media(total_frames)))
    monkeypatch.setattr(streaming_transfer, "_get_prompt_sample_data", Mock(return_value={"caption": ["prompt"]}))
    warnings: list[str] = []
    monkeypatch.setattr(streaming_transfer.log, "warning", warnings.append)
    sample_args = _sample(model_copy=Mock(return_value=SimpleNamespace()))

    streaming_transfer.prepare_streaming_transfer_input(
        sample_args, _settings(teacher_forcing_frames_per_chunk=chunk_size), _PORT
    )

    assert warnings == [
        f"Requested {limit + 1} latent frames but AR transfer checkpoints were trained on clips of at "
        f"most {limit} latent frames; quality may degrade past the trained horizon."
    ]


# --- batch members (transfer.py:1670-1700) --------------------------------------------------------------------------------


def test_batch_preparation_prepares_every_member_then_judges_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    members = [_prepared(seed=1), _prepared(seed=2, total_frames=13)]
    prepare = Mock(side_effect=members)
    monkeypatch.setattr(streaming_transfer, "prepare_streaming_transfer_input", prepare)
    samples, settings = [_sample(name="a"), _sample(name="b")], _settings()

    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.prepare_streaming_transfer_batch_inputs(samples, settings, _PORT)

    assert str(excinfo.value) == "Streaming Transfer batches require one total_frames; got [9, 13]"
    assert [call.args for call in prepare.call_args_list] == [
        (samples[0], settings, _PORT),
        (samples[1], settings, _PORT),
    ]

    members = [_prepared(seed=1), _prepared(seed=2)]
    monkeypatch.setattr(streaming_transfer, "prepare_streaming_transfer_input", Mock(side_effect=members))
    assert streaming_transfer.prepare_streaming_transfer_batch_inputs(samples, settings, _PORT) == members


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (
            {"hint_key": TransferHintKey.EDGE},
            "Streaming Transfer batches require one hint_key; got "
            "[<TransferHintKey.DEPTH: 'depth'>, <TransferHintKey.EDGE: 'edge'>]",
        ),
        ({"total_frames": 13}, "Streaming Transfer batches require one total_frames; got [9, 13]"),
        ({"height": 8}, "Streaming Transfer batches require one height; got [4, 8]"),
        ({"width": 8}, "Streaming Transfer batches require one width; got [6, 8]"),
        (
            {"sample_args": _sample(show_control_condition=True)},
            "Streaming Transfer batch members must use identical show_control_condition/show_input",
        ),
        (
            {"sample_args": _sample(show_input=True)},
            "Streaming Transfer batch members must use identical show_control_condition/show_input",
        ),
        ({"sample_args": _sample(num_steps=4)}, "Streaming Transfer batches require one num_steps; got [35, 4]"),
        ({"sample_args": _sample(shift=3.0)}, "Streaming Transfer batches require one shift; got [5.0, 3.0]"),
        (
            {"sample_args": _sample(normalize_cfg=True)},
            "Streaming Transfer batches require one normalize_cfg; got [False, True]",
        ),
        ({"sample_args": _sample(guidance=4.5)}, "Streaming Transfer batches require one guidance; got [1.0, 4.5]"),
    ],
    ids=[
        "hint",
        "frames",
        "height",
        "width",
        "show-control",
        "show-input",
        "steps",
        "shift",
        "normalize-cfg",
        "guidance",
    ],
)
def test_batch_members_must_agree_on_what_one_generation_shares(second: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.validate_streaming_transfer_batch_inputs([_prepared(), _prepared(**second)])
    assert str(excinfo.value) == message


def test_show_input_needs_the_input_clip_of_every_member() -> None:
    frames = torch.zeros(3, 9, 4, 6, dtype=torch.uint8)  # [3,T,H,W]
    with_input = _prepared(sample_args=_sample(show_input=True), input_frames=frames)
    without_input = _prepared(sample_args=_sample(show_input=True))
    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.validate_streaming_transfer_batch_inputs([with_input, without_input])
    assert str(excinfo.value) == "show_input requires vision_path for every streaming Transfer batch member"
    streaming_transfer.validate_streaming_transfer_batch_inputs([with_input, with_input])
    streaming_transfer.validate_streaming_transfer_batch_inputs([_prepared(), _prepared(seed=8, prompt="other")])
    streaming_transfer.validate_streaming_transfer_batch_inputs([])


# --- the latent partition (transfer.py:1702-1720) -------------------------------------------------------------------------


def test_streaming_control_pixel_ranges_use_singleton_prime_and_fixed_chunks() -> None:
    assert streaming_transfer.streaming_control_pixel_ranges(9, 4, 4) == [(0, 1), (1, 17), (17, 33)]
    assert streaming_transfer.streaming_control_pixel_ranges(4, 1, 4) == [(0, 1), (1, 5), (5, 9), (9, 13)]
    assert streaming_transfer.streaming_control_pixel_ranges(1, 4, 4) == [(0, 1)]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((0, 1, 4), "latent_frames must be positive, got 0"),
        ((5, 0, 4), "chunk_size must be positive, got 0"),
        ((8, 4, 4), "Streaming causal Transfer requires a complete final latent chunk; got [5, 8) with C=4"),
    ],
    ids=["latent-frames", "chunk-size", "partial-chunk"],
)
def test_streaming_control_pixel_ranges_refuse_an_invalid_partition(
    arguments: tuple[int, int, int], message: str
) -> None:
    with pytest.raises(ValueError) as excinfo:
        streaming_transfer.streaming_control_pixel_ranges(*arguments)
    assert str(excinfo.value) == message
