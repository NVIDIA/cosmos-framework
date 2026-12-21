# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU scheduler checks that the installed vLLM re-prefills a clean
transcript: no leftovers of evicted turns, starting at the oldest retained
frame."""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("vllm")
import torch
from vllm.config import DeviceConfig, VllmConfig
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.streaming.retention import StreamingRetentionParams
from vllm.v1.structured_output import StructuredOutputManager

STOP_TOKEN = 128001
# A re-prefill triggers above reprefill_threshold * this (0.7 * 10000).
MODEL_MAX_POSITION = 10_000


def _make_retention(**kw) -> StreamingRetentionParams:
    kw.setdefault("max_video_segments", 30)
    kw.setdefault("max_session_tokens", 4000)
    kw.setdefault("reprefill_threshold", 0.7)
    return StreamingRetentionParams(**kw)


def _create_scheduler() -> Scheduler:
    vllm_config = VllmConfig(device_config=DeviceConfig("cpu"))
    vllm_config.model_config = MagicMock()
    vllm_config.model_config.skip_tokenizer_init = True
    vllm_config.model_config.is_multimodal_model = False
    vllm_config.model_config.supports_multimodal_inputs = False
    # A truthy MagicMock here would trip the encoder-decoder assert in
    # Scheduler.__init__ (mm_budget is None for non-multimodal configs).
    vllm_config.model_config.is_encoder_decoder = False
    vllm_config.model_config.max_model_len = 1024
    vllm_config.model_config.enable_return_routed_experts = False
    vllm_config.model_config.uses_mrope = True
    # Retention sessions are rejected under async scheduling; this suite
    # models the deployed config (async scheduling off).
    vllm_config.scheduler_config.async_scheduling = False
    # Real int (a bare MagicMock would coerce via __int__ to a garbage
    # value); this is the operand of should_trigger_reprefill.
    vllm_config.model_config.hf_text_config.max_position_embeddings = MODEL_MAX_POSITION
    vllm_config.cache_config = MagicMock()
    vllm_config.cache_config.num_gpu_blocks = 1000
    vllm_config.cache_config.enable_prefix_caching = False
    kv_cache_config = KVCacheConfig(
        num_blocks=1000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=16,
        hash_block_size=16,
    )


def _mro(req_id: str, token: int, max_cached_position: int | None = None):
    return ModelRunnerOutput(
        req_ids=[req_id],
        req_id_to_index={req_id: 0},
        sampled_token_ids=[[token]],
        logprobs=None,
        prompt_logprobs_dict={req_id: None},
        pooler_output=[],
        max_cached_positions=(
            {req_id: max_cached_position} if max_cached_position is not None else {}
        ),
    )


# Frame 0 opens the session: system prompt, frame, question. Later frames are
# turns of their own: lead-in, frame, end of turn.
_SYSTEM = list(range(1, 21))
_QUESTION = list(range(30, 40))
_LEAD = [50, 51, 52]
_TURN_END = [53, 54, 55]
_FRAME_TOKENS = 24


def _frame(index: int) -> list[int]:
    return [900 + index] * _FRAME_TOKENS


def _stream_frames(scheduler: Scheduler, leads: list[list[int]]) -> Request:
    """Stream one frame per lead-in (frame 0 ignores its lead-in), each
    answered with the single token 100 + index, keeping two frame turns. The
    last answer ends above the position threshold, so the idle session
    re-prefills."""
    rid = "sess-frames"
    scheduler.max_num_encoder_input_tokens = 4096
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=4096)
    retention = _make_retention(max_video_segments=2)
    for index, lead in enumerate(leads):
        before, after = (_SYSTEM, _QUESTION) if index == 0 else (lead, _TURN_END)
        scheduler.add_request(
            Request(
                request_id=rid,
                prompt_token_ids=before + _frame(index) + after,
                mm_features=[
                    MultiModalFeatureSpec(
                        data=MultiModalKwargsItem.dummy(),
                        modality="image",
                        identifier=f"frame{index}",
                        mm_position=PlaceholderRange(
                            offset=len(before), length=_FRAME_TOKENS
                        ),
                    )
                ],
                sampling_params=SamplingParams(
                    stop_token_ids=[STOP_TOKEN],
                    max_tokens=16,
                    extra_args={"streaming_retention": retention},
                ),
                pooling_params=None,
                resumable=True,
            )
        )
        scheduler.update_from_output(scheduler.schedule(), _mro(rid, 100 + index))
        over_threshold = index == len(leads) - 1
        scheduler.update_from_output(
            scheduler.schedule(),
            _mro(rid, STOP_TOKEN, max_cached_position=7500 if over_threshold else None),
        )
    return scheduler.requests[rid]


def test_reprefill_starts_over_from_oldest_retained_frame():
    """Recomputed as they are, the edges of evicted turns would be read as
    text: turn headers with no frame, each followed by a reply. The
    re-prefilled prompt must instead be what a session starting at the oldest
    retained frame holds: system prompt, that frame, the question, its reply,
    then the newer turns."""
    scheduler = _create_scheduler()
    session = _stream_frames(scheduler, [_LEAD] * 5)

    assert session.reprefill_count == 1
    expected = (
        _SYSTEM + _frame(3) + _QUESTION + [103]
        + _LEAD + _frame(4) + _TURN_END + [104]
    )  # fmt: skip
    assert list(session.all_token_ids) == expected
    assert session.prompt_token_ids == expected
    assert session.num_prompt_tokens == len(expected)
    assert session.streaming_residue_ranges == []
    assert [(f.identifier, f.mm_position.offset) for f in session.mm_features] == [
        ("frame3", len(_SYSTEM)),
        ("frame4", expected.index(904)),
    ]
    anchor_end = len(_SYSTEM) + _FRAME_TOKENS + len(_QUESTION)
    assert [
        (s.segment_type, s.token_range, s.pinned) for s in session.session_history
    ] == [
        ("user_text", (0, anchor_end), True),
        ("assistant_text", (anchor_end, anchor_end + 1), False),
        ("video", (anchor_end + 1, len(expected) - 1), False),
        ("assistant_text", (len(expected) - 1, len(expected)), False),
    ]

    out = scheduler.schedule()
    (new,) = out.scheduled_new_reqs
    assert new.is_reprefill
    assert new.prompt_token_ids == expected
    assert out.num_scheduled_tokens[session.request_id] == len(expected)


def test_reprefill_keeps_first_turn_when_frame_turns_differ():
    """A frame turn with text of its own (here a per-frame label in the
    lead-in) cannot donate its frame to the first turn, whose own label would
    then describe the wrong frame. The first turn stays, with its reply;
    fragments and replies of evicted turns still go."""
    leads = [[50, 51, 600 + index, 52] for index in range(5)]
    session = _stream_frames(_create_scheduler(), leads)

    assert session.reprefill_count == 1
    assert list(session.all_token_ids) == (
        _SYSTEM + _frame(0) + _QUESTION + [100]
        + leads[3] + _frame(3) + _TURN_END + [103]
        + leads[4] + _frame(4) + _TURN_END + [104]
    )  # fmt: skip
    assert [f.identifier for f in session.mm_features] == [
        "frame0",
        "frame3",
        "frame4",
    ]
