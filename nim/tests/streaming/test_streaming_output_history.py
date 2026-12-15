# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Installed-vLLM regression for retained frontend metadata and token usage.

Adapted from streaming-vLLM f3e0ee163f, with terminal statistics/tracing coverage.
Only the external trace exporter is replaced; processing uses the patched vLLM.
"""

import pytest

pytest.importorskip("vllm")

from vllm.sampling_params import SamplingParams
from vllm.tracing import SpanAttributes
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine import output_processor
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import IterationStats

EOT, IMAGE = 151645, 151655


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_streaming_prompt_metadata_and_cumulative_usage(monkeypatch, retained, queued):
    spans = []
    monkeypatch.setattr(
        output_processor, "instrument_manual", lambda **kwargs: spans.append(kwargs)
    )
    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    params = SamplingParams(
        detokenize=False,
        extra_args={"streaming_retention": {}} if retained else None,
    )

    def add_frame(index):
        request = EngineCoreRequest(
            request_id="session",
            external_req_id="session",
            prompt_token_ids=[IMAGE, index],
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=float(index),
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            resumable=True,
        )
        processor.add_request(request, f"frame {index}" if index % 2 == 0 else None)
        return request

    frame_count = 200
    requests, outputs = [add_frame(0)], []
    accumulated_prompt = ""
    for index in range(frame_count):
        if queued and index + 1 < frame_count:
            requests.append(add_frame(index + 1))
        result = processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="session",
                    new_token_ids=[42, EOT],
                    finish_reason=FinishReason.STOP,
                )
            ],
            engine_core_timestamp=float(index + 1),
            iteration_stats=IterationStats(),
        )
        output = result.request_outputs[0]
        outputs.append(output)
        prompt = f"frame {index}" if index % 2 == 0 else None
        accumulated_prompt += prompt or ""
        expected_ids = (
            [IMAGE, index]
            if retained
            else [
                token
                for frame in range(min(index + 1 + queued, frame_count))
                for token in (IMAGE, frame)
            ]
        )
        assert output.prompt_token_ids == expected_ids
        assert output.prompt == (prompt if retained else accumulated_prompt)
        assert output.outputs[0].token_ids[-2:] == [42, EOT]
        assert not output.finished
        assert not result.reqs_to_abort
        if not queued and index + 1 < frame_count:
            requests.append(add_frame(index + 1))

    state = processor.request_states["session"]
    assert state.prompt_len == 2 * frame_count
    if retained:
        assert len(state.prompt_token_ids) == 2
        assert all(
            request.prompt_token_ids == [IMAGE, i] for i, request in enumerate(requests)
        )
        assert all(
            output.prompt_token_ids == [IMAGE, i] for i, output in enumerate(outputs)
        )

    # Terminate through the real output path so request statistics and the
    # exported trace both report cumulative usage, despite bounded metadata.
    final_stats = IterationStats()
    final = processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="session",
                new_token_ids=[],
                finish_reason=FinishReason.ABORT,
            )
        ],
        engine_core_timestamp=float(frame_count + 1),
        iteration_stats=final_stats,
    )
    assert final.request_outputs[0].finished
    assert not processor.request_states
    assert final_stats.finished_requests[0].num_prompt_tokens == 2 * frame_count
    assert final_stats.finished_requests[0].num_generation_tokens == 2 * frame_count
    attributes = spans[0]["attributes"]
    assert attributes[SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS] == 2 * frame_count
    assert attributes[SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS] == 2 * frame_count
