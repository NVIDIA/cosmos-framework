# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tensor checks against the installed vLLM storage implementation."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("vllm")
import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.multimodal.utils import set_mm_embedding_modality
from vllm.sampling_params import SamplingParams
from vllm.v1.streaming.encoder_cache import compact_encoder_cache_tensor
from vllm.v1.streaming.retention import StreamingRetentionParams
from vllm.v1.worker import gpu_model_runner
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


def _feature(identifier):
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=0, length=2),
    )


@pytest.mark.parametrize("strided", [False, True])
def test_retained_feature_owns_storage_without_changing_values(strided):
    batch = torch.arange(96, dtype=torch.bfloat16).reshape(12, 8)
    frame = batch[4:8, ::2] if strided else batch[4:8]
    compact = compact_encoder_cache_tensor(frame)
    assert torch.equal(compact, frame)
    assert compact.dtype == frame.dtype
    assert compact.is_contiguous()
    assert (
        compact.untyped_storage().nbytes() == compact.numel() * compact.element_size()
    )
    batch.zero_()
    assert compact.count_nonzero() == compact.numel()


def test_already_compact_feature_is_reused():
    frame = torch.ones((4, 8), dtype=torch.bfloat16)
    assert compact_encoder_cache_tensor(frame) is frame


@pytest.mark.parametrize("threshold", [0.7, 1.0, None])
def test_v1_copies_only_persistent_frames_and_preserves_modality(
    monkeypatch, threshold
):
    batch = torch.arange(96, dtype=torch.bfloat16).reshape(12, 8)
    original = list(batch.split(4))
    original[2] = original[2].clone()
    for output in original:
        set_mm_embedding_modality(output, "image")
    extra = (
        {"streaming_retention": {"reprefill_threshold": threshold}}
        if threshold is not None
        else None
    )
    runner = object.__new__(GPUModelRunner)
    runner.requests = {
        "stream": SimpleNamespace(sampling_params=SamplingParams(extra_args=extra)),
        "ordinary": SimpleNamespace(sampling_params=SamplingParams()),
    }
    hashes = ["retained", "ordinary", "compact"]
    runner._batch_mm_inputs_from_scheduler = lambda _: (
        hashes,
        [("image", {})] * 3,
        [("stream", None), ("ordinary", None), ("stream", None)],
    )
    runner.observability_config = None
    runner.lora_config = None
    runner.is_multimodal_pruning_enabled = False
    runner.requires_sequential_video_encoding = False
    runner.encoder_cudagraph_manager = None
    runner.device = torch.device("cpu")
    runner.model = SimpleNamespace(embed_multimodal=lambda **_: list(original))
    runner.timed_encoder_operation = lambda *args: nullcontext()
    runner.encoder_cache = {}
    runner.maybe_save_ec_to_connector = lambda *args: None
    monkeypatch.setattr(
        gpu_model_runner,
        "group_and_batch_mm_kwargs",
        lambda *args, **kwargs: [("image", 3, {})],
    )
    scheduler = SimpleNamespace(ec_manager_metadata=None, free_encoder_mm_hashes=[])
    with torch.inference_mode():
        returned = runner._execute_mm_encoder(scheduler)
    for key, before, after in zip(hashes, original, returned):
        assert runner.encoder_cache[key] is after
        assert torch.equal(after, before)
        assert after.modality == "image"
    if threshold == 0.7:
        assert returned[0] is not original[0]
        assert returned[0].untyped_storage().nbytes() == 4 * 8 * 2
    else:
        assert returned[0] is original[0]
    assert returned[1] is original[1]
    assert returned[2] is original[2]


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize(
    "retention",
    [
        {"reprefill_threshold": 0.7},
        StreamingRetentionParams(),
        {"reprefill_threshold": 1.0},
        None,
    ],
)
def test_v2_shared_hash_keeps_only_retained_storage(strided, retention):
    cache = EncoderCache()
    params = SamplingParams(extra_args={"streaming_retention": retention})
    cache.add_request("retained", [_feature("shared")], params)
    cache.add_request("ordinary", [_feature("shared"), _feature("ordinary")])
    batch = torch.arange(32, dtype=torch.bfloat16).reshape(2, 2, 8)
    shared = batch[0, :, ::2] if strided else batch[0]
    set_mm_embedding_modality(shared, "image")
    ordinary = batch[1]
    outputs = [shared, ordinary]
    state = MagicMock()
    state.encoder_cache = cache
    state.encoder_runner.prepare_mm_inputs.return_value = (
        ["shared", "ordinary"],
        [("image", MagicMock())] * 2,
    )
    state.encoder_runner.execute_mm_encoder.return_value = outputs
    with torch.inference_mode():
        ModelState.execute_mm_encoder(state, {"ordinary": [0, 1]})
    actual = cache.encoder_outputs["shared"]
    assert torch.equal(actual, shared)
    assert actual.modality == "image"
    assert outputs[0] is actual
    assert cache.encoder_outputs["ordinary"] is ordinary
    assert outputs[1] is ordinary
    persistent = retention is not None and retention != {"reprefill_threshold": 1.0}
    if persistent:
        assert (
            actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
        )
        assert actual.untyped_storage().data_ptr() != batch.untyped_storage().data_ptr()
    else:
        assert actual is shared


def test_v2_adopts_cache_hits_once_and_clears_request_ownership():
    cache = EncoderCache()
    feature = _feature("shared")
    batch = torch.ones(2, 2, 8)
    cached_view = batch[0]
    set_mm_embedding_modality(cached_view, "image")
    cache.encoder_outputs["shared"] = cached_view
    params = SamplingParams(
        extra_args={"streaming_retention": StreamingRetentionParams()}
    )
    cache.add_request("stream", [feature], params)
    compact = cache.encoder_outputs["shared"]
    assert torch.equal(compact, cached_view)
    assert compact.modality == "image"
    assert (
        compact.untyped_storage().nbytes() == compact.numel() * compact.element_size()
    )
    cache.remove_request("stream")
    assert not cache.persistent_requests and not cache.mm_features
    assert cache.encoder_outputs["shared"] is compact
    cache.add_request("stream", [feature], params)
    assert cache.encoder_outputs["shared"] is compact
    outputs = [compact]
    cache.cache_encoder_outputs(["shared"], outputs)
    assert outputs[0] is compact
    cache.free_encoder_cache("shared")
    assert not cache.encoder_outputs
    cache.add_request("stream", [feature])
    outputs = [batch[0]]
    cache.cache_encoder_outputs(["shared"], outputs)
    assert cache.encoder_outputs["shared"] is outputs[0]
    assert outputs[0].untyped_storage().data_ptr() == batch.untyped_storage().data_ptr()
    cache.reset_encoder_cache()
    assert not cache.encoder_outputs
    cache.remove_request("stream")
    assert not cache.persistent_requests and not cache.mm_features
