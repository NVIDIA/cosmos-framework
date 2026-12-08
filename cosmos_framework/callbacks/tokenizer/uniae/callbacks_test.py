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

"""Tests for tokenizer training callbacks."""

import copy
import json
import math
import multiprocessing as mp
import os
import pickle
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

pytestmark = [pytest.mark.CPU]


@pytest.fixture(autouse=True)
def clear_object_identity_snapshot_environment() -> Iterator[None]:
    """Prevent callback-exported worker snapshot metadata from leaking between tests."""
    variable_names = (
        "TOKENIZER_OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT",
        "TOKENIZER_OBJECT_IDENTITY_SNAPSHOT_SHA256",
    )
    previous_values = {name: os.environ.get(name) for name in variable_names}
    for name in variable_names:
        os.environ.pop(name, None)
    yield
    for name, previous_value in previous_values.items():
        if previous_value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous_value


@pytest.mark.L1
def test_multi_video_visualization_replay_restores_each_generated_label_once() -> None:
    """Extraction plus real replay construction must not duplicate Dense-VL video labels."""
    from cosmos_framework.callbacks.tokenizer.uniae.common import (
        _extract_vqa_question_text_from_prompt,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import QWEN3_SPEC
    from cosmos_framework.runtime.manifests.tokenizer_uniae_text import TextDecoderWrapper

    prompt = (
        "<|im_start|>user\n"
        "Video 1: "
        "<0.0 seconds><|vision_start|><|image_pad|><|vision_end|>"
        "<0.5 seconds><|vision_start|><|image_pad|><|vision_end|>"
        "\nVideo 2: "
        "<0.0 seconds><|vision_start|><|image_pad|><|vision_end|>"
        "<0.5 seconds><|vision_start|><|image_pad|><|vision_end|>"
        "\nWhat changed between the videos?<|im_end|>\n"
    )
    visual_media_types = ["video", "video"]
    question = _extract_vqa_question_text_from_prompt(
        prompt,
        "qwen3",
        visual_media_types=visual_media_types,
    )

    assert question == "<image>\n<image>\nWhat changed between the videos?"

    class CharacterTokenizer:
        """Encode ordinary text injectively so label token subsequences remain inspectable."""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [1_000_000 + ord(character) for character in text]

    builder = cast(
        Any,
        SimpleNamespace(
            spec=QWEN3_SPEC,
            image_token_id=QWEN3_SPEC.distinct_image_pad_token_id,
            video_token_id=QWEN3_SPEC.distinct_video_pad_token_id,
        ),
    )
    user_turn, _ = TextDecoderWrapper._build_vqa_user_turn_with_visual_blocks(
        builder,
        tokenizer=CharacterTokenizer(),
        question=question,
        image_token_counts_by_visual=[2, 2],
        image_token_block_counts_by_visual=[[1, 1], [1, 1]],
        image_token_block_prefixes_by_visual=[
            ["<0.0 seconds>", "<0.5 seconds>"],
            ["<0.0 seconds>", "<0.5 seconds>"],
        ],
        visual_media_types=visual_media_types,
    )

    def count_subsequence(sequence: list[int], subsequence: list[int]) -> int:
        """Count exact ordinary-text token subsequences in the constructed user turn."""
        return sum(
            sequence[offset : offset + len(subsequence)] == subsequence
            for offset in range(len(sequence) - len(subsequence) + 1)
        )

    tokenizer = CharacterTokenizer()
    assert count_subsequence(user_turn, tokenizer.encode("Video 1: ")) == 1
    assert count_subsequence(user_turn, tokenizer.encode("Video 2: ")) == 1


@pytest.mark.L1
def test_dataloader_state_callback_accepts_hydra_stream_worker_mapping() -> None:
    """Hydra materializes the configured manifest as DictConfig before callback construction."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers=OmegaConf.create({"vqa": 4, "image_rec_256": 2}),
    )

    assert callback.expected_stream_workers == {"image_rec_256": 2, "vqa": 4}


@pytest.mark.L1
@pytest.mark.parametrize("timeout_seconds", [True, 0, -1, 1.5])
def test_dataloader_state_callback_rejects_invalid_snapshot_timeout(timeout_seconds: object) -> None:
    """Manifest filesystem deadlines must be explicit positive whole seconds."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    with pytest.raises(ValueError, match="must be a positive integer"):
        DataLoaderStateCallback(object_identity_snapshot_timeout_seconds=cast(Any, timeout_seconds))


@pytest.mark.L1
@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="requires POSIX interval timers")
def test_object_identity_snapshot_deadline_interrupts_stalled_filesystem_work() -> None:
    """Rank zero must escape manifest filesystem work before the GPU-idle reaper window."""
    from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import (
        _object_identity_snapshot_deadline,
    )

    with pytest.raises(TimeoutError, match="checkpoint snapshot creation exceeded its 1-second"):
        with _object_identity_snapshot_deadline(1, operation="checkpoint snapshot creation"):
            signal.pause()


@pytest.mark.L1
def test_object_identity_snapshot_deadline_warns_when_callback_runs_off_main_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A callback-thread deadline bypass must be visible instead of silently becoming unbounded."""
    from cosmos_framework.callbacks.tokenizer.uniae import dataloader_state as dataloader_state_module

    messages: list[str] = []
    completed = threading.Event()
    monkeypatch.setattr(dataloader_state_module.log, "warning", lambda message: messages.append(str(message)))

    def run_manifest_work() -> None:
        with dataloader_state_module._object_identity_snapshot_deadline(
            300,
            operation="checkpoint snapshot creation",
        ):
            completed.set()

    callback_thread = threading.Thread(target=run_manifest_work)
    callback_thread.start()
    callback_thread.join(timeout=2)

    assert not callback_thread.is_alive()
    assert completed.is_set()
    assert messages == [
        "Tokenizer object identity checkpoint snapshot creation is proceeding without its configured "
        "300-second filesystem deadline because the callback is not running on the main thread."
    ]


@pytest.mark.L1
def test_dataloader_state_callback_emits_bounded_sample_key_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resume canaries should trace accepted samples and consumed raw rows inside the configured window."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.callbacks.tokenizer.uniae import dataloader_state as dataloader_state_module

    messages: list[tuple[str, bool]] = []
    monkeypatch.setattr(DataLoaderStateCallback, "_current_rank", classmethod(lambda cls: 3))
    monkeypatch.setattr(
        dataloader_state_module.log,
        "info",
        lambda message, rank0_only=True: messages.append((str(message), bool(rank0_only))),
    )
    callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        sample_trace_start_iteration=10,
        sample_trace_end_iteration=12,
    )
    callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=100))
    vqa_data_batch = {
        "collate_dropped_samples": torch.tensor(1.0),  # []
        "collate_raw_samples": torch.tensor(2.0),  # []
        "collate_used_samples": torch.tensor(1.0),  # []
        "packed_sample_keys": [["sample-a"]],
        "packed_source_urls": [["s3://bucket/vqa.tar"]],
        "sample_epoch": torch.tensor([0, 0], dtype=torch.long),  # [N]
        "sample_index": torch.tensor([11, 12], dtype=torch.long),  # [N]
        "sample_rank": torch.tensor([3, 3], dtype=torch.long),  # [N]
        "sample_resume_anchor_epoch": torch.tensor([0, 0], dtype=torch.long),  # [N]
        "sample_resume_anchor_index": torch.tensor([10, 10], dtype=torch.long),  # [N]
        "sample_resume_anchor_sample_offset": torch.tensor([0, 0], dtype=torch.long),  # [N]
        "sample_stream_name": ["vqa", "vqa"],
        "sample_topology_fingerprint": ["topology", "topology"],
        "sample_worker_id": torch.tensor([0, 0], dtype=torch.long),  # [N]
    }
    reconstruction_data_batch = {
        "collate_dropped_samples": torch.tensor(0.0),  # []
        "collate_raw_samples": torch.tensor(1.0),  # []
        "collate_used_samples": torch.tensor(1.0),  # []
        "sample_epoch": torch.tensor([2], dtype=torch.long),  # [N]
        "sample_index": torch.tensor([7], dtype=torch.long),  # [N]
        "sample_rank": torch.tensor([3], dtype=torch.long),  # [N]
        "sample_stream_name": ["reconstruction"],
        "sample_topology_fingerprint": ["topology"],
        "sample_worker_id": torch.tensor([1], dtype=torch.long),  # [N]
    }
    loss = torch.tensor(0.0)  # []

    callback.on_training_step_batch_end(None, vqa_data_batch, {"task_type": "image_vqa_p16"}, loss, iteration=9)
    callback.on_training_step_batch_end(None, vqa_data_batch, {"task_type": "image_vqa_p16"}, loss, iteration=10)
    callback.on_training_step_batch_end(
        None, reconstruction_data_batch, {"task_type": "image_rec_p16"}, loss, iteration=10
    )
    callback.on_training_step_batch_end(None, vqa_data_batch, {"task_type": "image_vqa_p16"}, loss, iteration=12)

    assert len(messages) == 2
    records = [json.loads(message.split(" ", 1)[1]) for message, rank0_only in messages if not rank0_only]
    assert [record["microbatch_index"] for record in records] == [0, 1]
    assert all(record["iteration"] == 10 for record in records)
    assert all(record["loss"] == 0.0 for record in records)
    assert all(record["rank"] == 3 for record in records)
    assert records[0]["task_type"] == "image_vqa_p16"
    assert records[0]["packed_sample_keys"] == [["sample-a"]]
    assert records[0]["packed_source_urls"] == [["s3://bucket/vqa.tar"]]
    assert records[0]["collate_counts"] == {"dropped": 1, "raw": 2, "used": 1}
    assert [cursor["sample_index"] for cursor in records[0]["consumed_sample_cursors"]] == [11, 12]
    assert records[1]["task_type"] == "image_rec_p16"
    assert records[1]["packed_sample_keys"] == []
    assert records[1]["packed_source_urls"] == []
    assert records[1]["collate_counts"] == {"dropped": 0, "raw": 1, "used": 1}
    assert records[1]["consumed_sample_cursors"] == [
        {
            "anchor_epoch": 2,
            "anchor_index": 0,
            "anchor_sample_offset": 0,
            "epoch": 2,
            "rank": 3,
            "sample_index": 7,
            "stream_name": "reconstruction",
            "topology_fingerprint": "topology",
            "worker_id": 1,
        }
    ]


@pytest.mark.L1
def test_dataloader_state_callback_saves_and_loads_no_replace_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """DataLoaderStateCallback should checkpoint no-replace worker offsets."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(distributor_type="no_replace")
    callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=10))
    batch = {
        "sample_stream_name": ["stream_a", "stream_b", "stream_b"],
        "sample_rank": torch.tensor([0, 0, 0], dtype=torch.long),  # [N]
        "sample_worker_id": torch.tensor([0, 1, 1], dtype=torch.long),  # [N]
        "sample_epoch": torch.tensor([0, 2, 2], dtype=torch.long),  # [N]
        "sample_index": torch.tensor([5, 7, 9], dtype=torch.long),  # [N]
        "sample_topology_fingerprint": ["a" * 64, "b" * 64, "b" * 64],
    }

    callback.on_training_step_batch_end(
        model=cast(Any, None),
        data_batch=batch,
        output_batch={},
        loss=torch.tensor(0.0),
        iteration=10,
    )
    callback.on_save_checkpoint_start(model=cast(Any, None), iteration=10)
    state_dict: dict[str, Any] = {}
    callback.on_save_checkpoint(model=cast(Any, None), state_dict=state_dict)

    assert state_dict["dataloader"] == {
        "format": "no_replace_stream_rank_worker_v3",
        "source_git_commit": "",
        "workers": {
            "stream_a:0:0": {
                "stream_name": "stream_a",
                "rank": 0,
                "worker_id": 0,
                "anchor_epoch": 0,
                "anchor_index": 0,
                "anchor_sample_offset": 0,
                "sample_offset": 5,
                "topology_fingerprint": "a" * 64,
            },
            "stream_b:0:1": {
                "stream_name": "stream_b",
                "rank": 0,
                "worker_id": 1,
                "anchor_epoch": 2,
                "anchor_index": 0,
                "anchor_sample_offset": 0,
                "sample_offset": 9,
                "topology_fingerprint": "b" * 64,
            },
        },
    }

    restored = DataLoaderStateCallback(distributor_type="no_replace")
    restored.on_load_checkpoint(model=cast(Any, None), state_dict=state_dict)

    assert restored.state[("stream_b", 0, 1)].index == 9
    env_payload = json.loads(os.environ["NSL_STATE_JSON"])
    assert env_payload["stream_b"]["1"] == {
        "epoch": 2,
        "anchor_epoch": 2,
        "anchor_index": 0,
        "anchor_sample_offset": 0,
        "sample_offset": 9,
        "topology_fingerprint": "b" * 64,
    }
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_is_packed_resume_safe() -> None:
    """Accepted VQA source coverage should count packed rows and survive exact resume."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    with pytest.raises(ValueError, match="requires a stream name"):
        DataLoaderStateCallback(
            distributor_type="no_replace",
            source_coverage_stream_name="vqa",
        )
    with pytest.raises(ValueError, match="requires accepted-sample source coverage"):
        DataLoaderStateCallback(
            distributor_type="no_replace",
            source_coverage_ignored_sources=("source_a",),
        )
    with pytest.raises(ValueError, match="must be a subset"):
        DataLoaderStateCallback(
            distributor_type="no_replace",
            source_coverage_stream_name="vqa",
            source_coverage_expected_sources=("source_a",),
            source_coverage_ignored_sources=("source_b",),
            source_coverage_deadline_iteration=10,
        )

    callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_deadline_iteration=10,
    )
    callback._track_source_coverage(
        {
            "sample_stream_name": ["vqa"],
            "packed_dataset_names": [["source_a", None]],
        },
        iteration=9,
    )
    saved_state = callback.state_dict()
    assert saved_state["source_coverage"] == {
        "stream_name": "vqa",
        "expected_sources": ("source_a", "source_b"),
        "ignored_sources": (),
        "deadline_iteration": 10,
        "observed_sources": ("source_a",),
        "verified": False,
    }

    resumed_callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_deadline_iteration=10,
    )
    resumed_callback.load_state_dict(saved_state)
    resumed_callback._track_source_coverage(
        {
            "sample_stream_name": ["vqa"],
            "packed_dataset_names": [["source_b"]],
        },
        iteration=10,
    )

    assert resumed_callback._source_coverage_observed_sources == {"source_a", "source_b"}
    assert resumed_callback._source_coverage_verified is True

    checkpoint_callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_deadline_iteration=10,
    )
    checkpoint_callback._source_coverage_observed_sources = {"source_a", "source_b"}
    checkpoint_callback.on_save_checkpoint_start(model=cast(Any, None), iteration=5)
    assert checkpoint_callback.state_dict()["source_coverage"]["verified"] is True


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_migrates_ignored_sources() -> None:
    """A legacy checkpoint may add audited ignored sources without changing its stream cursor."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    legacy_callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b", "source_c"),
        source_coverage_deadline_iteration=10,
    )
    legacy_callback._source_coverage_observed_sources = {"source_a", "source_b"}
    legacy_state = legacy_callback.state_dict()
    legacy_state["source_coverage"].pop("ignored_sources")

    resumed_callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b", "source_c"),
        source_coverage_ignored_sources=("source_c",),
        source_coverage_deadline_iteration=10,
    )
    resumed_callback.load_state_dict(legacy_state)

    assert resumed_callback._source_coverage_observed_sources == {"source_a", "source_b"}
    assert resumed_callback._source_coverage_verified is True
    assert resumed_callback.state_dict()["source_coverage"]["ignored_sources"] == ("source_c",)
    resumed_callback.on_save_checkpoint_start(model=cast(Any, None), iteration=10)

    incomplete_callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b", "source_c"),
        source_coverage_ignored_sources=("source_c",),
        source_coverage_deadline_iteration=10,
    )
    incomplete_legacy_state = copy.deepcopy(legacy_state)
    incomplete_legacy_state["source_coverage"]["observed_sources"] = ("source_a",)
    incomplete_callback.load_state_dict(incomplete_legacy_state)

    assert incomplete_callback._source_coverage_verified is False
    with pytest.raises(RuntimeError, match=r"missing=\['source_b'\]"):
        incomplete_callback.on_save_checkpoint_start(model=cast(Any, None), iteration=10)

    mismatched_callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b", "source_c"),
        source_coverage_ignored_sources=("source_b",),
        source_coverage_deadline_iteration=10,
    )
    with pytest.raises(RuntimeError, match="source coverage configuration changed"):
        mismatched_callback.load_state_dict(resumed_callback.state_dict())


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_allows_ignored_source_observation() -> None:
    """An ignored coverage source remains a valid stream member if a row is accepted later."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="no_replace",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_ignored_sources=("source_b",),
        source_coverage_deadline_iteration=10,
    )
    callback._track_source_coverage(
        {
            "sample_stream_name": ["vqa"],
            "packed_dataset_names": [["source_a", "source_b"]],
        },
        iteration=10,
    )

    assert callback._source_coverage_observed_sources == {"source_a", "source_b"}
    assert callback._source_coverage_verified is True


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_rejects_excessive_metadata_nesting() -> None:
    """Malformed packed metadata should fail clearly without recursive stack exhaustion."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    maximum_depth_value: Any = "source_a"
    for _ in range(8):
        maximum_depth_value = [maximum_depth_value]
    assert list(DataLoaderStateCallback._iter_packed_dataset_names(maximum_depth_value)) == ["source_a"]

    excessive_depth_value = [maximum_depth_value]
    with pytest.raises(RuntimeError, match="nesting exceeds 8 container levels"):
        list(DataLoaderStateCallback._iter_packed_dataset_names(excessive_depth_value))

    excessive_empty_depth_value: Any = []
    for _ in range(8):
        excessive_empty_depth_value = [excessive_empty_depth_value]
    with pytest.raises(RuntimeError, match="nesting exceeds 8 container levels"):
        list(DataLoaderStateCallback._iter_packed_dataset_names(excessive_empty_depth_value))


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_fails_at_deadline() -> None:
    """Production should fail closed when a frozen source is missing at the deadline."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_deadline_iteration=10,
    )
    with pytest.raises(RuntimeError, match=r"missing=\['source_b'\]"):
        callback._track_source_coverage(
            {
                "sample_stream_name": ["vqa"],
                "packed_dataset_names": [["source_a"]],
            },
            iteration=10,
        )

    checkpoint_callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_deadline_iteration=10,
    )
    checkpoint_callback._source_coverage_observed_sources = {"source_a"}
    checkpoint_callback.on_save_checkpoint_start(model=cast(Any, None), iteration=9)
    assert checkpoint_callback._source_coverage_verified is False
    checkpoint_callback.on_save_checkpoint_end(model=cast(Any, None), iteration=9)
    with pytest.raises(RuntimeError, match=r"iteration=10, missing=\['source_b'\]"):
        checkpoint_callback.on_save_checkpoint_start(model=cast(Any, None), iteration=10)


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_unions_all_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline assertion should verify the union of packed sources across ranks."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 0)

    def fake_all_gather_object(object_list: list[Any], obj: Any) -> None:
        assert obj == {"source_a"}
        object_list[0] = obj
        object_list[1] = {"source_b"}

    monkeypatch.setattr(dataloader_state_module.dist, "all_gather_object", fake_all_gather_object)
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        source_coverage_stream_name="vqa",
        source_coverage_expected_sources=("source_a", "source_b"),
        source_coverage_deadline_iteration=10,
    )
    callback._track_source_coverage(
        {
            "sample_stream_name": ["vqa"],
            "packed_dataset_names": [["source_a"]],
        },
        iteration=10,
    )

    assert callback._source_coverage_observed_sources == {"source_a", "source_b"}
    assert callback._source_coverage_verified is True


def _distributed_source_coverage_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_directory: str,
) -> None:
    """Exercise accepted-source coverage with real Gloo collectives."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        callback = DataLoaderStateCallback(
            distributor_type="stream_scoped",
            source_coverage_stream_name="vqa",
            source_coverage_expected_sources=("source_a", "source_b"),
            source_coverage_deadline_iteration=10,
        )
        local_source = "source_a" if rank == 0 else "source_b"
        callback._track_source_coverage(
            {
                "sample_stream_name": ["vqa"],
                "packed_dataset_names": [[local_source]],
            },
            iteration=10,
        )

        incomplete_callback = DataLoaderStateCallback(
            distributor_type="stream_scoped",
            source_coverage_stream_name="vqa",
            source_coverage_expected_sources=("source_a", "source_b"),
            source_coverage_deadline_iteration=10,
        )
        incomplete_callback._source_coverage_observed_sources = {"source_a"}
        checkpoint_error = ""
        try:
            incomplete_callback.on_save_checkpoint_start(model=cast(Any, None), iteration=10)
        except RuntimeError as error:
            checkpoint_error = str(error)

        result_path = Path(result_directory) / f"rank_{rank}.pkl"
        with open(result_path, "wb") as handle:
            pickle.dump(
                {
                    "checkpoint_error": checkpoint_error,
                    "observed_sources": sorted(callback._source_coverage_observed_sources),
                    "verified": callback._source_coverage_verified,
                },
                handle,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
def test_dataloader_state_callback_source_coverage_real_gloo(tmp_path: Path) -> None:
    """All ranks should verify the union and fail together at a checkpoint deadline."""
    world_size = 2
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    preflight_init = tmp_path / "source_coverage_gloo_preflight"
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{preflight_init}",
            rank=0,
            world_size=1,
        )
        dist.destroy_process_group()
    except RuntimeError as error:
        message = str(error)
        if "Operation not permitted" in message or "Cannot resolve" in message:
            pytest.skip(f"gloo unavailable in this environment: {message}")
        raise

    init_file = tmp_path / "source_coverage_dist_init"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_source_coverage_worker,
            args=(rank, world_size, f"file://{init_file}", str(tmp_path)),
        )
        for rank in range(world_size)
    ]

    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"

        for rank in range(world_size):
            with open(tmp_path / f"rank_{rank}.pkl", "rb") as handle:
                result = pickle.load(handle)
            assert result["observed_sources"] == ["source_a", "source_b"]
            assert result["verified"] is True
            assert "iteration=10, missing=['source_b']" in result["checkpoint_error"]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.L1
def test_dataloader_state_callback_dcp_component_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    """DCP should bind the tokenizer callback and preserve its directly loaded state."""
    from cosmos_framework.checkpoint.dcp import _DataloaderWrapper  # noqa: I001
    from cosmos_framework.callbacks.tokenizer.uniae import (
        DataLoaderStateCallback,
        NoReplaceShardlistState,
    )

    callback = DataLoaderStateCallback(distributor_type="no_replace")
    callback.state[("vqa", 0, 1)] = NoReplaceShardlistState(
        stream_name="vqa",
        rank=0,
        worker_id=1,
        epoch=3,
        index=41,
        anchor_index=2,
        anchor_sample_offset=6,
        topology_fingerprint="a" * 64,
    )
    wrapper = _DataloaderWrapper(cast(Any, SimpleNamespace(_callbacks=[callback])))

    assert wrapper.has_state()
    component_state = wrapper.state_dict()
    assert component_state["workers"] == {
        "vqa:0:1": {
            "stream_name": "vqa",
            "rank": 0,
            "worker_id": 1,
            "anchor_epoch": 3,
            "anchor_index": 2,
            "anchor_sample_offset": 6,
            "sample_offset": 41,
            "topology_fingerprint": "a" * 64,
        }
    }

    restored = DataLoaderStateCallback(distributor_type="no_replace")
    restored_wrapper = _DataloaderWrapper(cast(Any, SimpleNamespace(_callbacks=[restored])))
    restored_wrapper.load_state_dict(component_state)
    restored.on_load_checkpoint(model=cast(Any, None), state_dict={})

    assert restored.state[("vqa", 0, 1)].index == 41
    assert restored.state[("vqa", 0, 1)].anchor_sample_offset == 6
    assert json.loads(os.environ["NSL_STATE_JSON"])["vqa"]["1"] == {
        "epoch": 3,
        "anchor_epoch": 3,
        "anchor_index": 2,
        "anchor_sample_offset": 6,
        "sample_offset": 41,
        "topology_fingerprint": "a" * 64,
    }
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)


@pytest.mark.L1
def test_dataloader_state_callback_persists_all_stream_scoped_distributors() -> None:
    """Production resume state must cover reconstruction streams as well as no-replace VQA."""
    from cosmos_framework.callbacks.tokenizer.uniae import (
        DataLoaderStateCallback,
        NoReplaceShardlistState,
    )

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers={"reconstruction": 2, "vqa": 1},
    )
    callback.state[("reconstruction", 0, 1)] = NoReplaceShardlistState(
        stream_name="reconstruction",
        rank=0,
        worker_id=1,
        index=7,
        topology_fingerprint="a" * 64,
    )

    assert callback.has_checkpoint_state() is True
    state_dict = callback.state_dict()
    assert state_dict["expected_stream_workers"] == {"reconstruction": 2, "vqa": 1}
    assert state_dict["workers"]["reconstruction:0:0"]["sample_offset"] == 0
    assert state_dict["workers"]["reconstruction:0:1"]["sample_offset"] == 7
    assert state_dict["workers"]["vqa:0:0"]["sample_offset"] == 0
    callback._publish_rank_state_to_env()
    env_payload = json.loads(os.environ["NSL_STATE_JSON"])
    assert set(env_payload) == {"reconstruction", "vqa"}
    assert set(env_payload["reconstruction"]) == {"0", "1"}
    assert env_payload["reconstruction"]["0"]["sample_offset"] == 0
    assert env_payload["reconstruction"]["1"]["sample_offset"] == 7

    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers={"reconstruction": 2, "vqa": 1},
    )
    restored.load_state_dict(state_dict)
    assert restored.state[("reconstruction", 0, 0)].index == 0
    assert restored.state[("reconstruction", 0, 1)].index == 7
    assert restored.state[("vqa", 0, 0)].index == 0


@pytest.mark.L1
@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("rank", True),
        ("worker_id", "0"),
        ("anchor_epoch", 1.5),
        ("anchor_index", -1),
        ("anchor_sample_offset", False),
        ("sample_offset", "7"),
    ],
)
def test_dataloader_state_callback_rejects_noncanonical_exact_cursor_fields(
    field_name: str,
    invalid_value: object,
) -> None:
    """Exact checkpoint cursors must not accept lossy scalar coercions."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    worker_state: dict[str, object] = {
        "stream_name": "reconstruction",
        "rank": 0,
        "worker_id": 0,
        "anchor_epoch": 0,
        "anchor_index": 1,
        "anchor_sample_offset": 2,
        "sample_offset": 3,
        "topology_fingerprint": "a" * 64,
    }
    worker_state[field_name] = invalid_value
    callback = DataLoaderStateCallback(distributor_type="no_replace")

    with pytest.raises(RuntimeError, match="Invalid nonnegative integer"):
        callback.load_state_dict(
            {
                "format": "no_replace_stream_rank_worker_v3",
                "source_git_commit": "",
                "workers": {"reconstruction:0:0": worker_state},
            }
        )


@pytest.mark.L1
@pytest.mark.parametrize(
    ("worker_key", "fingerprint", "error_match"),
    [
        ("wrong:0:0", "a" * 64, "does not match embedded identity"),
        ("reconstruction:0:0", "abc123", "Invalid topology fingerprint"),
        ("reconstruction:0:0", "", "missing its topology fingerprint"),
    ],
)
def test_dataloader_state_callback_rejects_invalid_exact_worker_identity(
    worker_key: str,
    fingerprint: str,
    error_match: str,
) -> None:
    """Exact state keys and fingerprints must bind the embedded worker identity."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(distributor_type="no_replace")
    with pytest.raises(RuntimeError, match=error_match):
        callback.load_state_dict(
            {
                "format": "no_replace_stream_rank_worker_v3",
                "source_git_commit": "",
                "workers": {
                    worker_key: {
                        "stream_name": "reconstruction",
                        "rank": 0,
                        "worker_id": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 1,
                        "anchor_sample_offset": 2,
                        "sample_offset": 3,
                        "topology_fingerprint": fingerprint,
                    }
                },
            }
        )


@pytest.mark.L1
def test_stream_scoped_dataloader_state_rejects_missing_worker_manifest() -> None:
    """Old checkpoints without complete stream coverage cannot claim exact reconstruction resume."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers={"reconstruction": 2},
    )
    with pytest.raises(RuntimeError, match="expected stream/worker manifest"):
        callback.load_state_dict(
            {
                "format": "no_replace_stream_rank_worker_v3",
                "source_git_commit": "",
                "workers": {},
            }
        )


@pytest.mark.L1
def test_stream_scoped_dataloader_state_rejects_surplus_worker_cursor() -> None:
    """A manifest-bound checkpoint must reject unconfigured stream or worker cursors."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers={"reconstruction": 1},
    )
    state_dict = callback.state_dict()
    state_dict["workers"]["unexpected:0:0"] = {
        "stream_name": "unexpected",
        "rank": 0,
        "worker_id": 0,
        "anchor_epoch": 0,
        "anchor_index": 0,
        "anchor_sample_offset": 0,
        "sample_offset": 0,
        "topology_fingerprint": "",
    }

    with pytest.raises(RuntimeError, match="outside the expected stream/worker manifest"):
        callback.load_state_dict(state_dict)


@pytest.mark.L1
@pytest.mark.parametrize("invalid_worker_count", [True, "1", 1.5, 0, -1])
def test_stream_scoped_dataloader_state_rejects_noncanonical_saved_worker_manifest(
    invalid_worker_count: object,
) -> None:
    """Saved worker counts must not pass through Python's bool/int equality."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers={"reconstruction": 1},
    )
    with pytest.raises(RuntimeError, match="worker_count"):
        callback.load_state_dict(
            {
                "format": "no_replace_stream_rank_worker_v3",
                "source_git_commit": "",
                "expected_stream_workers": {"reconstruction": invalid_worker_count},
                "workers": {},
            }
        )


@pytest.mark.L1
def test_dataloader_state_callback_rejects_source_commit_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """A production DCP resume must use the source commit recorded with its dataloader state."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "current-commit")
    callback = DataLoaderStateCallback(distributor_type="no_replace")
    state_dict = {
        "format": "no_replace_stream_rank_worker_v2",
        "source_git_commit": "saved-commit",
        "workers": {},
    }

    with pytest.raises(RuntimeError, match="does not match current source"):
        callback.load_state_dict(state_dict)


@pytest.mark.L1
def test_dataloader_state_callback_persists_shared_object_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resume must restore the original run-wide object manifest before workers start."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        OBJECT_IDENTITY_MANIFEST_ID_ENV,
        OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
    )

    original_root = tmp_path / "original-manifest"
    monkeypatch.delenv(OBJECT_IDENTITY_MANIFEST_ID_ENV, raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, str(original_root))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    callback.on_train_start(model=None, iteration=0)
    checkpoint_state = callback.state_dict()
    manifest_id = checkpoint_state["object_identity_manifest_id"]

    monkeypatch.setenv(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, str(tmp_path / "new-launch-manifest"))
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    restored.load_state_dict(checkpoint_state)
    restored.on_train_start(model=None, iteration=10)

    assert os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] == str(original_root)
    assert os.environ[OBJECT_IDENTITY_MANIFEST_ID_ENV] == manifest_id
    assert restored.state_dict()["object_identity_manifest_id"] == manifest_id


@pytest.mark.L1
def test_dataloader_state_callback_requires_and_persists_finalized_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fixed-work experiment arms must bind the exact preflight-finalized entry set."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        ObjectIdentity,
        PinnedObjectIdentityManifest,
    )

    manifest_root = tmp_path / "manifest"
    monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(manifest_root))
    manifest = PinnedObjectIdentityManifest(manifest_root)
    manifest.pin(
        "bucket/source/000001.tar",
        ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"),
    )
    finalized = manifest.finalize()
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_finalized_object_identity_manifest=True,
        require_source_git_commit=True,
    )

    callback.on_train_start(model=None, iteration=0)
    checkpoint_state = callback.state_dict()

    assert checkpoint_state["object_identity_finalized_snapshot"] == finalized.to_dict()
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_finalized_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    restored.load_state_dict(checkpoint_state)
    restored.on_train_start(model=None, iteration=10)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_missing_required_finalization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fixed-work arm must fail before workers start if preflight did not seal its manifest."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(tmp_path / "manifest"))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_finalized_object_identity_manifest=True,
        require_source_git_commit=True,
    )

    with pytest.raises(RuntimeError, match="not finalized"):
        callback.on_train_start(model=None, iteration=0)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_finalized_without_manifest_support() -> None:
    """Finalized-manifest enforcement cannot be configured without a manifest."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    with pytest.raises(ValueError, match="requires object identity manifest support"):
        DataLoaderStateCallback(require_finalized_object_identity_manifest=True)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_checkpointed_manifest_entry_replacement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A resumed worker must reject changed checkpoint-bound bytes on first access."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        ObjectIdentity,
        PinnedObjectIdentityManifest,
        clear_process_object_identity_manifests,
        get_configured_object_identity_manifest,
    )

    manifest_root = tmp_path / "manifest"
    monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(manifest_root))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    callback.on_train_start(model=None, iteration=0)
    manifest = PinnedObjectIdentityManifest(manifest_root)
    object_path = "bucket/source/000001.tar"
    manifest.pin(object_path, ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"))
    callback.on_save_checkpoint_start(model=None, iteration=10)
    checkpoint_state = callback.state_dict()

    entry_path = next((manifest_root / "entries").rglob("*.json"))
    entry_path.unlink()
    PinnedObjectIdentityManifest(manifest_root).pin(
        object_path,
        ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102"),
    )
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    restored.load_state_dict(checkpoint_state)

    restored.on_train_start(model=None, iteration=10)
    clear_process_object_identity_manifests()
    worker_manifest = get_configured_object_identity_manifest()
    assert worker_manifest is not None
    with pytest.raises(RuntimeError, match="checkpoint entry content changed"):
        worker_manifest.get(object_path)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_replacement_before_superseding_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A later checkpoint must inherit rather than re-bless its previously bound entry digests."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        ObjectIdentity,
        PinnedObjectIdentityManifest,
        clear_process_object_identity_manifests,
        get_configured_object_identity_manifest,
    )

    manifest_root = tmp_path / "manifest"
    monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(manifest_root))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    callback.on_train_start(model=None, iteration=0)
    manifest = PinnedObjectIdentityManifest(manifest_root)
    object_path = "bucket/source/000001.tar"
    manifest.pin(object_path, ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"))
    callback.on_save_checkpoint_start(model=None, iteration=10)
    callback.on_save_checkpoint_end(model=None, iteration=10)

    entry_path = next((manifest_root / "entries").rglob("*.json"))
    entry_path.unlink()
    PinnedObjectIdentityManifest(manifest_root).pin(
        object_path,
        ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102"),
    )

    callback.on_save_checkpoint_start(model=None, iteration=20)
    superseding_checkpoint_state = callback.state_dict()
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    restored.load_state_dict(superseding_checkpoint_state)

    restored.on_train_start(model=None, iteration=20)
    clear_process_object_identity_manifests()
    worker_manifest = get_configured_object_identity_manifest()
    assert worker_manifest is not None
    with pytest.raises(RuntimeError, match="checkpoint entry content changed"):
        worker_manifest.get(object_path)


@pytest.mark.L1
def test_dataloader_state_callback_resume_skips_full_entry_scan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resume preflight must validate only the compact index before workers start."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        ObjectIdentity,
        PinnedObjectIdentityManifest,
    )

    manifest_root = tmp_path / "manifest"
    monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(manifest_root))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    callback.on_train_start(model=None, iteration=0)
    PinnedObjectIdentityManifest(manifest_root).pin(
        "bucket/source/000001.tar",
        ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"),
    )
    callback.on_save_checkpoint_start(model=None, iteration=10)
    checkpoint_state = callback.state_dict()

    def fail_full_entry_scan(*args: object, **kwargs: object) -> dict[str, bytes]:
        del args, kwargs
        raise AssertionError("resume reopened every manifest entry")

    monkeypatch.setattr(PinnedObjectIdentityManifest, "_validate_snapshot_entries", fail_full_entry_scan)
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    restored.load_state_dict(checkpoint_state)

    restored.on_train_start(model=None, iteration=10)

    snapshot = checkpoint_state["object_identity_snapshot"]
    assert os.environ["TOKENIZER_OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT"] == str(snapshot["entry_count"])
    assert os.environ["TOKENIZER_OBJECT_IDENTITY_SNAPSHOT_SHA256"] == snapshot["content_sha256"]


@pytest.mark.L1
def test_dataloader_state_callback_rejects_missing_strict_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Strict production resume must not accept empty source or object-manifest provenance."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    monkeypatch.delenv("TOKENIZER_SOURCE_GIT_COMMIT", raising=False)
    with pytest.raises(RuntimeError, match="TOKENIZER_SOURCE_GIT_COMMIT"):
        callback.on_train_start(model=None, iteration=0)

    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(tmp_path / "manifest"))
    with pytest.raises(RuntimeError, match="object_identity_manifest_root"):
        callback.load_state_dict(
            {
                "format": "no_replace_stream_rank_worker_v3",
                "source_git_commit": "source-commit",
                "workers": {},
            }
        )


@pytest.mark.L1
def test_dataloader_state_callback_persists_exact_staged_source_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Diagnostic exact resume must persist and compare the staged source-tree digest."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_source_git_commit=True,
        require_source_tree_sha256=True,
    )
    callback.on_train_start(model=None, iteration=0)
    checkpoint_state = callback.state_dict()
    assert checkpoint_state["source_tree_sha256"] == "a" * 64

    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_source_git_commit=True,
        require_source_tree_sha256=True,
    )
    restored.load_state_dict(checkpoint_state)
    restored.on_train_start(model=None, iteration=0)

    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    with pytest.raises(RuntimeError, match="source tree does not match"):
        restored.load_state_dict(checkpoint_state)


@pytest.mark.L1
def test_dataloader_state_callback_allows_exact_source_tree_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    """A named immutable source tree may resume once and records the current tree on its next save."""
    from cosmos_framework.callbacks.tokenizer.uniae import (
        TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV,
        DataLoaderStateCallback,
    )

    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    saved = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True).state_dict()
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    monkeypatch.setenv(TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV, "a" * 64)
    restored = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)

    restored.load_state_dict(saved)

    assert restored.state_dict()["source_tree_sha256"] == "b" * 64


@pytest.mark.L1
def test_dataloader_state_callback_rejects_malformed_source_tree_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    """The source-tree migration capability must itself be one exact lowercase SHA256."""
    from cosmos_framework.callbacks.tokenizer.uniae import (
        TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV,
        DataLoaderStateCallback,
    )

    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    saved = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True).state_dict()
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    monkeypatch.setenv(TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV, "A" * 64)
    restored = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)

    with pytest.raises(RuntimeError, match="lowercase SHA256"):
        restored.load_state_dict(saved)


@pytest.mark.L1
def test_dataloader_state_callback_emits_rank_bound_execution_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay evidence must bind every process to one Slurm job, source tree, and launch config."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    messages: list[str] = []
    monkeypatch.setattr(
        dataloader_state_module.log,
        "info",
        lambda message, **_kwargs: messages.append(str(message)),
    )
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "b" * 64)
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_source_tree_sha256=True,
        require_config_sha256=True,
    )

    callback.on_train_start(model=None, iteration=0)

    receipt_line = next(
        message
        for message in messages
        if message.startswith(f"{dataloader_state_module.EXECUTION_RECEIPT_LOG_PREFIX} ")
    )
    receipt = json.loads(receipt_line.split(" ", 1)[1])
    assert receipt == {
        "config_sha256": "b" * 64,
        "rank": 0,
        "schema_version": 1,
        "slurm_job_id": 12345,
        "source_tree_sha256": "a" * 64,
        "world_size": 1,
    }


@pytest.mark.L1
def test_dataloader_state_callback_rejects_changed_launch_config_on_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact resume must reject behavior-changing CLI configuration drift."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "b" * 64)
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_source_tree_sha256=True,
        require_config_sha256=True,
    )
    checkpoint_state = callback.state_dict()

    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "c" * 64)
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_source_tree_sha256=True,
        require_config_sha256=True,
    )
    with pytest.raises(RuntimeError, match="launch configuration does not match"):
        restored.load_state_dict(checkpoint_state)


@pytest.mark.L1
def test_dataloader_state_callback_binds_save_and_load_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resumed canary must expose the exact dataloader component saved at its boundary."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    messages: list[str] = []
    monkeypatch.setattr(
        dataloader_state_module.log,
        "info",
        lambda message, **_kwargs: messages.append(str(message)),
    )
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    callback = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)
    callback.on_save_checkpoint_start(model=None, iteration=250)
    checkpoint_state = callback.state_dict()
    callback.on_save_checkpoint_end(model=None, iteration=250)
    callback.on_save_checkpoint_success(iteration=250)

    restored = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)
    restored.load_state_dict(checkpoint_state)
    restored.on_load_checkpoint_end(
        model=None,
        iteration=250,
        checkpoint_path="uniae/all_lance/checkpoints/iter_000000250.pt",
    )

    save_line = next(
        message
        for message in messages
        if message.startswith(f"{dataloader_state_module.CHECKPOINT_SAVE_RECEIPT_LOG_PREFIX} ")
    )
    load_line = next(
        message
        for message in messages
        if message.startswith(f"{dataloader_state_module.CHECKPOINT_LOAD_RECEIPT_LOG_PREFIX} ")
    )
    save_receipt = json.loads(save_line.split(" ", 1)[1])
    load_receipt = json.loads(load_line.split(" ", 1)[1])
    assert save_receipt["dataloader_state_sha256"] == load_receipt["dataloader_state_sha256"]
    assert save_receipt["iteration"] == load_receipt["iteration"] == 250
    assert load_receipt["checkpoint_path"].endswith("iter_000000250.pt")
    assert save_receipt["source_tree_sha256"] == load_receipt["source_tree_sha256"] == "a" * 64


@pytest.mark.L1
def test_dataloader_state_callback_publishes_acceptance_before_save_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The externally visible receipt must imply that acceptance is already durable."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        dataloader_state_module.log,
        "info",
        lambda message, **_kwargs: events.append(("log", str(message))),
    )
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "b" * 64)
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_source_tree_sha256=True,
        require_config_sha256=True,
    )
    callback.config = SimpleNamespace(checkpoint=SimpleNamespace(require_tokenizer_acceptance_marker=True))
    callback.trainer = SimpleNamespace(
        checkpointer=SimpleNamespace(
            publish_tokenizer_checkpoint_acceptance=lambda payload: events.append(("publish", dict(payload)))
        )
    )
    callback.on_save_checkpoint_start(model=None, iteration=20)
    callback.state_dict()
    callback.on_save_checkpoint_end(model=None, iteration=20)
    callback.on_save_checkpoint_success(iteration=20)

    receipt_events = [
        event for event in events if event[0] == "publish" or "TOKENIZER_DATALOADER_CHECKPOINT_SAVE" in event[1]
    ]
    assert [event[0] for event in receipt_events] == ["publish", "log"]
    assert receipt_events[0][1]["iteration"] == 20


@pytest.mark.L1
def test_dataloader_state_callback_binds_delayed_save_success_to_its_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed save callback must not publish the next checkpoint's dataloader digest."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback
    from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import NoReplaceShardlistState

    messages: list[str] = []
    monkeypatch.setattr(
        dataloader_state_module.log,
        "info",
        lambda message, **_kwargs: messages.append(str(message)),
    )
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    callback = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)
    state_key = ("stream", 0, 0)
    callback.state[state_key] = NoReplaceShardlistState(
        stream_name="stream",
        rank=0,
        worker_id=0,
        index=20,
        topology_fingerprint="b" * 64,
    )

    callback.on_save_checkpoint_start(model=None, iteration=20)
    checkpoint_20: dict[str, Any] = {"iteration": 20}
    callback.on_save_checkpoint(model=None, state_dict=checkpoint_20)
    callback.on_save_checkpoint_end(model=None, iteration=20)

    callback.state[state_key].index = 40
    callback.on_save_checkpoint_start(model=None, iteration=40)
    checkpoint_40: dict[str, Any] = {"iteration": 40}
    callback.on_save_checkpoint(model=None, state_dict=checkpoint_40)

    # The iteration-20 uploader completes only after iteration 40 has captured
    # its distinct state, matching the asynchronous legacy-checkpointer race.
    callback.on_save_checkpoint_success(iteration=20)
    callback.on_save_checkpoint_end(model=None, iteration=40)
    callback.on_save_checkpoint_success(iteration=40)

    save_receipts = [
        json.loads(message.split(" ", 1)[1])
        for message in messages
        if message.startswith(f"{dataloader_state_module.CHECKPOINT_SAVE_RECEIPT_LOG_PREFIX} ")
    ]
    assert [receipt["iteration"] for receipt in save_receipts] == [20, 40]
    expected_digests = [
        callback._checkpoint_payload_sha256(checkpoint["dataloader"]) for checkpoint in (checkpoint_20, checkpoint_40)
    ]
    assert [receipt["dataloader_state_sha256"] for receipt in save_receipts] == expected_digests
    assert expected_digests[0] != expected_digests[1]

    with pytest.raises(RuntimeError, match="no matching dataloader state component"):
        callback.on_save_checkpoint_success(iteration=20)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_missing_or_malformed_source_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A required diagnostic tree identity must be a non-empty lowercase SHA256."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    callback = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)
    monkeypatch.delenv("TOKENIZER_SOURCE_TREE_SHA256", raising=False)
    with pytest.raises(RuntimeError, match="TOKENIZER_SOURCE_TREE_SHA256"):
        callback.on_train_start(model=None, iteration=0)

    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "A" * 64)
    with pytest.raises(RuntimeError, match="lowercase SHA256"):
        callback.on_train_start(model=None, iteration=0)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_cross_rank_source_tree_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank must execute the same diagnostic source snapshot."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)

    def fake_all_gather_object(gathered: list[object], local: object) -> None:
        if isinstance(local, bool):
            gathered[:] = [local, local]
        else:
            gathered[:] = [local, "b" * 64]

    monkeypatch.setattr(dataloader_state_module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "a" * 64)
    callback = DataLoaderStateCallback(distributor_type="stream_scoped", require_source_tree_sha256=True)

    with pytest.raises(RuntimeError, match="different staged source trees"):
        callback.on_train_start(model=None, iteration=0)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_positive_iteration_without_restored_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing DCP dataloader component must not silently restart strict data state."""
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(tmp_path / "fresh-manifest"))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    callback.on_load_checkpoint(model=None, state_dict={})

    with pytest.raises(RuntimeError, match="without restoring its dataloader checkpoint component"):
        callback.on_train_start(model=None, iteration=100)

    assert not (tmp_path / "fresh-manifest").exists()


@pytest.mark.L1
def test_dataloader_state_callback_rejects_cross_rank_manifest_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """All ranks must enter training with the identical persisted manifest."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 0)

    def fake_all_gather_object(gathered: list[object], local: object) -> None:
        if isinstance(local, bool):
            gathered[:] = [local, local]
            return
        assert isinstance(local, tuple)
        gathered[:] = [local, (local[0], "0" * 32, local[2], local[3])]

    monkeypatch.setattr(dataloader_state_module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(tmp_path / "manifest"))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )

    with pytest.raises(RuntimeError, match="different object identity manifests"):
        callback.on_train_start(model=None, iteration=0)


@pytest.mark.L1
def test_dataloader_state_callback_distributes_and_validates_one_checkpoint_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Distributed save/load ranks must share one rank-zero manifest snapshot."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 0)

    def fake_all_gather_object(gathered: list[object], local: object) -> None:
        gathered[:] = [local, local]

    monkeypatch.setattr(dataloader_state_module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(dataloader_state_module.dist, "broadcast_object_list", lambda payload, src: None)
    monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", raising=False)
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "source-commit")
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(tmp_path / "manifest"))
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    callback.on_train_start(model=None, iteration=0)
    callback.on_save_checkpoint_start(model=None, iteration=10)
    checkpoint_state = callback.state_dict()
    restored = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        require_object_identity_manifest=True,
        require_source_git_commit=True,
    )
    restored.load_state_dict(checkpoint_state)

    restored.on_train_start(model=None, iteration=10)


@pytest.mark.L1
def test_dataloader_state_callback_allows_explicit_source_commit_migration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-time explicit migration should accept only its named checkpoint source."""
    from cosmos_framework.callbacks.tokenizer.uniae import (
        TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_GIT_COMMIT_ENV,
        DataLoaderStateCallback,
    )

    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "current-commit")
    monkeypatch.setenv(TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_GIT_COMMIT_ENV, "saved-commit")
    callback = DataLoaderStateCallback(distributor_type="no_replace")
    state_dict = {
        "format": "no_replace_stream_rank_worker_v2",
        "source_git_commit": "saved-commit",
        "workers": {},
    }

    callback.load_state_dict(state_dict)

    assert callback.state == {}
    assert callback.state_dict()["source_git_commit"] == "current-commit"


@pytest.mark.L1
def test_dataloader_state_callback_restores_only_current_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """DataLoaderStateCallback should not replay rank-0 worker offsets on every rank."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 1)

    state_dict: dict[str, Any] = {
        "dataloader": {
            "format": "no_replace_rank_worker_v1",
            "workers": {
                "0:0": {"rank": 0, "worker_id": 0, "epoch": 3, "index": 11},
                "1:0": {"rank": 1, "worker_id": 0, "epoch": 7, "index": 19},
                "1:1": {"rank": 1, "worker_id": 1, "epoch": 7, "index": 23},
            },
        }
    }

    callback = DataLoaderStateCallback(distributor_type="no_replace")
    callback.on_load_checkpoint(model=cast(Any, None), state_dict=state_dict)

    assert ("default", 0, 0) not in callback.state
    assert callback.state[("default", 1, 0)].index == 0
    assert callback.state[("default", 1, 0)].anchor_index == 19
    env_payload = json.loads(os.environ["NSL_STATE_JSON"])
    assert env_payload["default"]["0"]["anchor_index"] == 19
    assert env_payload["default"]["0"]["sample_offset"] == 0
    assert env_payload["default"]["1"]["anchor_index"] == 23
    assert env_payload["default"]["1"]["sample_offset"] == 0
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)


@pytest.mark.L1
def test_dataloader_state_callback_rejects_impossible_rank_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    """A corrupt checkpoint must not hide cursors outside the current distributed topology."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 0)
    callback = DataLoaderStateCallback(
        distributor_type="stream_scoped",
        expected_stream_workers={"vqa": 1},
    )
    workers = {
        "vqa:0:0": {
            "stream_name": "vqa",
            "rank": 0,
            "worker_id": 0,
            "anchor_epoch": 0,
            "anchor_index": 0,
            "anchor_sample_offset": 0,
            "sample_offset": 0,
            "topology_fingerprint": "",
        },
        "vqa:2:0": {
            "stream_name": "vqa",
            "rank": 2,
            "worker_id": 0,
            "anchor_epoch": 0,
            "anchor_index": 0,
            "anchor_sample_offset": 0,
            "sample_offset": 0,
            "topology_fingerprint": "",
        },
    }

    with pytest.raises(RuntimeError, match="impossible rank"):
        callback.load_state_dict(
            {
                "format": "no_replace_stream_rank_worker_v3",
                "source_git_commit": "",
                "expected_stream_workers": {"vqa": 1},
                "workers": workers,
            }
        )


@pytest.mark.L1
def test_dataloader_state_callback_gathers_rank_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank-0 checkpoint payload should include no-replace offsets from every rank."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 0)

    def fake_all_gather_object(object_list: list[Any], obj: Any) -> None:
        object_list[0] = obj
        object_list[1] = {
            "remote_stream:1:0": {
                "stream_name": "remote_stream",
                "rank": 1,
                "worker_id": 0,
                "anchor_epoch": 4,
                "anchor_index": 3,
                "anchor_sample_offset": 0,
                "sample_offset": 17,
                "topology_fingerprint": "remote",
            }
        }

    monkeypatch.setattr(dataloader_state_module.dist, "all_gather_object", fake_all_gather_object)

    callback = DataLoaderStateCallback(distributor_type="no_replace")
    callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=10))
    batch = {
        "sample_stream_name": ["local_stream"],
        "sample_rank": torch.tensor([0], dtype=torch.long),  # [N]
        "sample_worker_id": torch.tensor([0], dtype=torch.long),  # [N]
        "sample_epoch": torch.tensor([2], dtype=torch.long),  # [N]
        "sample_index": torch.tensor([9], dtype=torch.long),  # [N]
    }
    callback.on_training_step_batch_end(
        model=cast(Any, None),
        data_batch=batch,
        output_batch={},
        loss=torch.tensor(0.0),
        iteration=10,
    )
    callback.on_save_checkpoint_start(model=cast(Any, None), iteration=10)

    state_dict: dict[str, Any] = {}
    callback.on_save_checkpoint(model=cast(Any, None), state_dict=state_dict)

    assert state_dict["dataloader"]["workers"] == {
        "local_stream:0:0": {
            "stream_name": "local_stream",
            "rank": 0,
            "worker_id": 0,
            "anchor_epoch": 2,
            "anchor_index": 0,
            "anchor_sample_offset": 0,
            "sample_offset": 9,
            "topology_fingerprint": "",
        },
        "remote_stream:1:0": {
            "stream_name": "remote_stream",
            "rank": 1,
            "worker_id": 0,
            "anchor_epoch": 4,
            "anchor_index": 3,
            "anchor_sample_offset": 0,
            "sample_offset": 17,
            "topology_fingerprint": "remote",
        },
    }
    assert callback._gathered_state is None


@pytest.mark.L1
def test_dataloader_state_callback_warns_when_saving_without_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-rank saves should not silently fall back to rank-local no-replace offsets."""
    import cosmos_framework.callbacks.tokenizer.uniae.dataloader_state as dataloader_state_module
    from cosmos_framework.callbacks.tokenizer.uniae import DataLoaderStateCallback

    warnings: list[str] = []
    monkeypatch.setattr(dataloader_state_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_state_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_state_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dataloader_state_module.log, "warning", lambda message: warnings.append(str(message)))

    callback = DataLoaderStateCallback(distributor_type="no_replace")
    callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=10))
    batch = {
        "sample_stream_name": ["local_stream"],
        "sample_rank": torch.tensor([0], dtype=torch.long),  # [N]
        "sample_worker_id": torch.tensor([0], dtype=torch.long),  # [N]
        "sample_epoch": torch.tensor([2], dtype=torch.long),  # [N]
        "sample_index": torch.tensor([9], dtype=torch.long),  # [N]
    }
    callback.on_training_step_batch_end(
        model=cast(Any, None),
        data_batch=batch,
        output_batch={},
        loss=torch.tensor(0.0),
        iteration=10,
    )

    state_dict: dict[str, Any] = {}
    callback.on_save_checkpoint(model=cast(Any, None), state_dict=state_dict)

    assert any("without a prior all-rank gather" in warning for warning in warnings)
    assert state_dict["dataloader"]["workers"] == {
        "local_stream:0:0": {
            "stream_name": "local_stream",
            "rank": 0,
            "worker_id": 0,
            "anchor_epoch": 2,
            "anchor_index": 0,
            "anchor_sample_offset": 0,
            "sample_offset": 9,
            "topology_fingerprint": "",
        }
    }


def _distributed_metrics_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_path: str,
) -> None:
    """Run a small distributed callback aggregation step."""
    from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
    from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

    class _FakeWandb:
        def __init__(self, enable_logging: bool) -> None:
            self.run = object() if enable_logging else None
            self.logged: list[tuple[dict[str, float], int]] = []

        def log(self, data: dict[str, float], step: int) -> None:
            self.logged.append((data, step))

    fake_wandb = _FakeWandb(enable_logging=rank == 0)
    callbacks_module.HAS_WANDB = True
    callbacks_module.wandb = fake_wandb

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        original_monotonic = callbacks_module.time.monotonic
        callback._step_start_time = 100.0
        callback._dataloader_elapsed = float(rank) + 0.5
        callbacks_module.time.monotonic = lambda: float(101 + rank)

        caption_loss = torch.tensor(1.0 if rank == 0 else 3.0)
        caption_tokens = torch.tensor(1.0 if rank == 0 else 3.0)
        caption_accuracy = torch.tensor(1.0 if rank == 0 else 0.0)
        caption_patches = torch.tensor(16.0 if rank == 0 else 8.0)
        caption_batch = {
            "loss_dict": {
                "train-image_caption_p16/itg_loss": caption_loss,
                "train-image_caption_p16/itg_perplexity": torch.tensor(math.exp(float(caption_loss.item()))),
                "train-image_caption_p16/itg_token_accuracy": caption_accuracy,
                "train-image_caption_p16/itg_num_valid_tokens": caption_tokens,
                "train-image_caption_p16/total_loss": caption_loss,
                "train-image_caption_p16/num_patches": caption_patches,
            },
            "task_type": "image_caption_p16",
        }
        callback.on_training_step_batch_end(None, {}, caption_batch, caption_loss, iteration=13)

        if rank == 1:
            rec_batch = {
                "loss_dict": {
                    "train-image_rec_p16/rec_loss": torch.tensor(5.0),
                    "train-image_rec_p16/logvar": torch.tensor(1.5),
                    "train-image_rec_p16/logvar_max": torch.tensor(4.0),
                    "train-image_rec_p16/logvar_min": torch.tensor(-3.0),
                    "train-image_rec_p16/total_loss": torch.tensor(6.0),
                    "train-image_rec_p16/collate_used_samples": torch.tensor(3.0),
                },
                "task_type": "image_rec_p16",
            }
            rec_data_batch = {
                "coords": torch.zeros((8, 5), dtype=torch.int),
            }
            callback.on_training_step_batch_end(None, rec_data_batch, rec_batch, torch.tensor(6.0), iteration=13)
            final_batch = rec_batch
            final_data_batch = rec_data_batch
            final_loss = torch.tensor(6.0)
        else:
            final_batch = caption_batch
            final_data_batch = {}
            final_loss = caption_loss

        try:
            callback.on_training_step_end(None, final_data_batch, final_batch, final_loss, iteration=13)
        finally:
            callbacks_module.time.monotonic = original_monotonic

        if rank == 0:
            with open(result_path, "wb") as handle:
                pickle.dump(fake_wandb.logged, handle)
    finally:
        dist.destroy_process_group()


def _distributed_validation_max_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_path: str,
) -> None:
    """Reduce interleaved validation maxima and weighted means on real Gloo ranks."""
    from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:

        class _CaptureValidationMetricsCallback(ValidationMetricsCallback):
            def _write_local_validation_summary(self, *, aggregated: dict[str, float], iteration: int) -> None:
                if rank != 0:
                    return
                with open(result_path, "wb") as handle:
                    pickle.dump((iteration, aggregated), handle)

        callback = _CaptureValidationMetricsCallback(log_to_wandb=False, write_local_summary=True)
        task_type = "tokenbench_480p"
        clean_metric = "__latent_denoising_clean_field_fullfield_blockmax_mse"
        noise_metric = "__latent_denoising_noise0p2_field_fullfield_blockmax_mse"
        metrics: dict[str, list[float | int | dict[str, float | int]]] = {
            "ordinary_metric": [
                {"sum": 2.0, "count": 2} if rank == 0 else {"sum": 9.0, "count": 3},
            ],
            clean_metric: [{"max": 0.16 if rank == 0 else 0.25}],
        }
        if rank == 1:
            metrics[noise_metric] = [{"max": 0.49}]
        callback._metrics_accum = {task_type: metrics}
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)
    finally:
        dist.destroy_process_group()


def _distributed_windowed_metrics_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_path: str,
) -> None:
    """Run an exact two-step distributed metric aggregation window."""
    from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
    from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

    class _FakeWandb:
        def __init__(self, enable_logging: bool) -> None:
            self.run = object() if enable_logging else None
            self.logged: list[tuple[dict[str, float], int]] = []

        def log(self, data: dict[str, float], step: int) -> None:
            self.logged.append((data, step))

    fake_wandb = _FakeWandb(enable_logging=rank == 0)
    callbacks_module.HAS_WANDB = True
    callbacks_module.wandb = fake_wandb

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        callback = MetricsLoggingCallback(
            log_interval=2,
            log_to_wandb=True,
            distributed_reduce_interval=2,
        )
        first_loss = torch.tensor(float(rank + 1))  # []
        first_batch = {
            "loss_dict": {
                "train-image_caption_p16/total_loss": first_loss,
            },
            "task_type": "image_caption_p16",
        }
        callback.on_training_step_batch_end(None, {}, first_batch, first_loss, iteration=1)
        callback.on_training_step_end(None, {}, first_batch, first_loss, iteration=1)
        if fake_wandb.logged:
            raise AssertionError("Windowed metrics logged before the reduction boundary.")

        second_loss = torch.tensor(float(3 * (rank + 1)))  # []
        second_batch = {
            "loss_dict": {
                "train-image_caption_p16/total_loss": second_loss,
            },
            "task_type": "image_caption_p16",
        }
        callback.on_training_step_batch_end(None, {}, second_batch, second_loss, iteration=2)
        callback.on_training_step_end(None, {}, second_batch, second_loss, iteration=2)

        if rank == 0:
            with open(result_path, "wb") as handle:
                pickle.dump(fake_wandb.logged, handle)
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
class TestSampleLogger:
    """Tests for SampleLogger class."""

    def test_sample_logger_init(self):
        """Test SampleLogger initialization."""
        from cosmos_framework.callbacks.tokenizer.uniae import SampleLogger

        logger = SampleLogger(log_every_n=10, max_samples=2)
        assert logger.log_every_n == 10
        assert logger.max_samples == 2
        assert logger.task_counts == {}

    def test_should_log_counting(self):
        """Test should_log counts correctly per task type."""
        from cosmos_framework.callbacks.tokenizer.uniae import SampleLogger

        logger = SampleLogger(log_every_n=3, max_samples=1)

        # First call should log (count=0, 0 % 3 == 0)
        assert logger.should_log("image_rec") is True
        assert logger.task_counts["image_rec"] == 1

        # Second and third should not log
        assert logger.should_log("image_rec") is False
        assert logger.should_log("image_rec") is False

        # Fourth should log (count=3, 3 % 3 == 0)
        assert logger.should_log("image_rec") is True

    def test_should_log_independent_tasks(self):
        """Test that different task types have independent counters."""
        from cosmos_framework.callbacks.tokenizer.uniae import SampleLogger

        logger = SampleLogger(log_every_n=2, max_samples=1)

        # Both should log on first call
        assert logger.should_log("image_rec") is True
        assert logger.should_log("video_rec") is True

        # Both should not log on second call
        assert logger.should_log("image_rec") is False
        assert logger.should_log("video_rec") is False

        # Both should log on third call
        assert logger.should_log("image_rec") is True
        assert logger.should_log("video_rec") is True

    def test_log_visuals_uses_vis_namespace_for_images(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Image reconstructions under vis/ keep the exact requested W&B key."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import SampleLogger

        logged: list[tuple[dict[str, object], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def Image(data: object) -> object:
                return data

            @staticmethod
            def log(data: dict[str, object], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        logger = SampleLogger(log_every_n=1, max_samples=1)
        original = torch.rand(1, 1, 3, 8, 8)
        reconstruction = torch.rand(1, 1, 3, 8, 8)

        logger.log_visuals(original, reconstruction, global_step=9, tag="vis/vae_image_rec")

        assert len(logged) == 1
        payload, step = logged[0]
        assert step == 9
        assert list(payload) == ["vis/vae_image_rec"]

    def test_log_visuals_uses_vis_namespace_for_single_video(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Single-video reconstructions under vis/ log to the root video key."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import SampleLogger

        logged: list[tuple[dict[str, object], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def Video(data: object, fps: int, format: str) -> dict[str, object]:
                return {"data": data, "fps": fps, "format": format}

            @staticmethod
            def log(data: dict[str, object], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        logger = SampleLogger(log_every_n=1, max_samples=1)
        original = torch.rand(1, 2, 3, 8, 8)
        reconstruction = torch.rand(1, 2, 3, 8, 8)

        logger.log_visuals(original, reconstruction, global_step=11, tag="vis/vae_video_rec")

        assert len(logged) == 1
        payload, step = logged[0]
        assert step == 11
        assert list(payload) == ["vis/vae_video_rec"]


@pytest.mark.L1
class TestMetricsLoggingCallback:
    """Tests for MetricsLoggingCallback."""

    def test_callback_init(self) -> None:
        """Test callback initialization."""
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        callback = MetricsLoggingCallback(log_interval=100, log_to_wandb=False)
        assert callback.log_interval == 100
        assert callback.log_to_wandb is False
        assert callback.distributed_reduce_interval == 1

        for invalid_interval in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="distributed_reduce_interval must be a positive integer"):
                MetricsLoggingCallback(distributed_reduce_interval=invalid_interval)  # type: ignore[arg-type]

    def test_callback_defers_and_exactly_reduces_optimizer_step_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Windowed aggregation should defer collectives and preserve exact metrics."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monotonic_values = iter([10.0, 10.1, 10.5, 10.7, 12.0])
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.time, "monotonic", lambda: next(monotonic_values))
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)

        callback = MetricsLoggingCallback(
            log_interval=2,
            log_to_wandb=True,
            distributed_reduce_interval=2,
        )

        first_loss = torch.tensor(1.0)  # []
        first_output = {
            "loss_dict": {
                "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(4.0),  # []
                "train-image_caption_p16/total_loss": torch.tensor(1.0),  # []
            },
            "task_type": "image_caption_p16",
        }
        callback.on_before_dataloading(iteration=1)
        callback.on_after_dataloading(iteration=1)
        callback.on_training_step_batch_end(None, {}, first_output, first_loss, iteration=1)
        callback.on_training_step_end(None, {}, first_output, first_loss, iteration=1)

        assert logged == []
        assert callback._optimizer_steps_accumulated == 1

        second_loss = torch.tensor(3.0)  # []
        second_output = {
            "loss_dict": {
                "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(6.0),  # []
                "train-image_caption_p16/total_loss": torch.tensor(3.0),  # []
            },
            "task_type": "image_caption_p16",
        }
        callback.on_before_dataloading(iteration=2)
        callback.on_after_dataloading(iteration=2)
        callback.on_training_step_batch_end(None, {}, second_output, second_loss, iteration=2)
        callback.on_training_step_end(None, {}, second_output, second_loss, iteration=2)

        assert len(logged) == 1
        metrics, step = logged[0]
        assert step == 2
        assert metrics["train/loss"] == pytest.approx(2.0)
        assert metrics["train-image_caption_p16/total_loss"] == pytest.approx(2.0)
        assert metrics["throughput/step_time_sec"] == pytest.approx(1.0)
        assert metrics["throughput/dataloader_time_sec"] == pytest.approx(0.15)
        assert metrics["throughput/caption_tokens_per_sec"] == pytest.approx(5.0)
        assert callback._optimizer_steps_accumulated == 0
        assert callback._accumulated_metrics == {}

    def test_callback_on_training_step_end(self) -> None:
        """Test callback handles training step end correctly."""
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=False)

        # Create mock data
        model = None
        data_batch = {}
        output_batch = {
            "loss_dict": {
                "train-image_rec/stats/total_loss": torch.tensor(1.5),
                "train-image_rec/reconstruction/rec_loss": torch.tensor(0.5),
            },
            "task_type": "image_rec",
        }
        loss = torch.tensor(1.5)

        # Should not raise
        callback.on_training_step_end(model, data_batch, output_batch, loss, iteration=1)

    def test_callback_skips_non_interval(self) -> None:
        """Test callback skips iterations not at log_interval."""
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        callback = MetricsLoggingCallback(log_interval=100, log_to_wandb=False)

        model = None
        data_batch = {}
        output_batch = {"loss_dict": {}, "task_type": "image_rec"}
        loss = torch.tensor(1.0)

        # Should not raise even with empty data at non-interval iterations
        callback.on_training_step_end(model, data_batch, output_batch, loss, iteration=50)

    def test_callback_logs_optimizer_step_average_loss(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test train/loss is averaged across micro-batches in one optimizer step."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)

        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        callback._step_start_time = time.monotonic() - 1.0

        loss1 = torch.tensor(0.001)
        output_batch1 = {
            "loss_dict": {
                "train-image_rec_p16/total_loss": torch.tensor(0.001),
            },
            "task_type": "image_rec_p16",
        }
        callback.on_training_step_batch_end(None, {}, output_batch1, loss1, iteration=1)

        loss2 = torch.tensor(0.003)
        output_batch2 = {
            "loss_dict": {
                "train-video_rec_p16/total_loss": torch.tensor(0.003),
            },
            "task_type": "video_rec_p16",
        }
        callback.on_training_step_batch_end(None, {}, output_batch2, loss2, iteration=1)
        callback.on_training_step_end(None, {}, output_batch2, loss2, iteration=1)

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 1
            merged_logs.update(payload)

        assert merged_logs["train/loss"] == pytest.approx(0.002, rel=1e-6)
        assert merged_logs["train-image_rec_p16/total_loss"] == pytest.approx(0.001, rel=1e-6)
        assert merged_logs["train-video_rec_p16/total_loss"] == pytest.approx(0.003, rel=1e-6)

    def test_callback_weights_itg_metrics_by_valid_tokens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ITG metrics use their exact denominator while total loss stays step-averaged."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)

        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        callback._step_start_time = time.monotonic() - 1.0

        output_batch1 = {
            "loss_dict": {
                "train-image_caption_p16/itg_loss": torch.tensor(1.0),
                "train-image_caption_p16/itg_perplexity": torch.tensor(math.exp(1.0)),
                "train-image_caption_p16/itg_token_accuracy": torch.tensor(1.0),
                "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(1.0),
                "train-image_caption_p16/itg_weighted_denominator": torch.tensor(2.0),
                "train-image_caption_p16/total_loss": torch.tensor(1.0),
                "train-image_caption_p16/num_patches": torch.tensor(16.0),
            },
            "task_type": "image_caption_p16",
        }
        output_batch2 = {
            "loss_dict": {
                "train-image_caption_p16/itg_loss": torch.tensor(3.0),
                "train-image_caption_p16/itg_perplexity": torch.tensor(math.exp(3.0)),
                "train-image_caption_p16/itg_token_accuracy": torch.tensor(0.0),
                "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(3.0),
                "train-image_caption_p16/itg_weighted_denominator": torch.tensor(1.0),
                "train-image_caption_p16/total_loss": torch.tensor(3.0),
                "train-image_caption_p16/num_patches": torch.tensor(8.0),
            },
            "task_type": "image_caption_p16",
        }

        callback.on_training_step_batch_end(None, {}, output_batch1, torch.tensor(1.0), iteration=7)
        callback.on_training_step_batch_end(None, {}, output_batch2, torch.tensor(3.0), iteration=7)
        callback.on_training_step_end(None, {}, output_batch2, torch.tensor(3.0), iteration=7)

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 7
            merged_logs.update(payload)

        expected_weighted_loss = (1.0 * 2.0 + 3.0 * 1.0) / 3.0
        expected_weighted_acc = (1.0 * 1.0 + 0.0 * 3.0) / 4.0
        assert merged_logs["train-image_caption_p16/itg_loss"] == pytest.approx(expected_weighted_loss, rel=1e-6)
        assert merged_logs["train-image_caption_p16/total_loss"] == pytest.approx(2.0, rel=1e-6)
        assert merged_logs["train-image_caption_p16/itg_token_accuracy"] == pytest.approx(
            expected_weighted_acc,
            rel=1e-6,
        )
        assert merged_logs["train-image_caption_p16/itg_perplexity"] == pytest.approx(
            math.exp(expected_weighted_loss),
            rel=1e-6,
        )

    def test_callback_ignores_zero_valid_token_itg_accuracy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Zero-valid-token ITG batches should not bias weighted accuracy aggregation."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)

        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        callback._step_start_time = time.monotonic() - 1.0

        zero_valid_batch = {
            "loss_dict": {
                "train-image_caption_p16/itg_loss": torch.tensor(0.0),
                "train-image_caption_p16/itg_perplexity": torch.tensor(1.0),
                "train-image_caption_p16/itg_token_accuracy": torch.tensor(0.0),
                "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(0.0),
                "train-image_caption_p16/total_loss": torch.tensor(0.0),
                "train-image_caption_p16/num_patches": torch.tensor(16.0),
            },
            "task_type": "image_caption_p16",
        }
        valid_batch = {
            "loss_dict": {
                "train-image_caption_p16/itg_loss": torch.tensor(2.0),
                "train-image_caption_p16/itg_perplexity": torch.tensor(math.exp(2.0)),
                "train-image_caption_p16/itg_token_accuracy": torch.tensor(0.5),
                "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(2.0),
                "train-image_caption_p16/total_loss": torch.tensor(2.0),
                "train-image_caption_p16/num_patches": torch.tensor(8.0),
            },
            "task_type": "image_caption_p16",
        }

        callback.on_training_step_batch_end(None, {}, zero_valid_batch, torch.tensor(0.0), iteration=9)
        callback.on_training_step_batch_end(None, {}, valid_batch, torch.tensor(2.0), iteration=9)
        callback.on_training_step_end(None, {}, valid_batch, torch.tensor(2.0), iteration=9)

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 9
            merged_logs.update(payload)

        assert merged_logs["train-image_caption_p16/itg_token_accuracy"] == pytest.approx(0.5, rel=1e-6)
        assert merged_logs["train-image_caption_p16/itg_loss"] == pytest.approx(2.0, rel=1e-6)

    def test_callback_weights_reconstruction_metrics_by_used_samples(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reconstruction losses should be sample-weighted and extrema preserved."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)

        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        callback._step_start_time = time.monotonic() - 1.0

        data_batch1 = {
            "coords": torch.zeros((2, 5), dtype=torch.int),
        }
        output_batch1 = {
            "loss_dict": {
                "train-image_rec_p16/rec_loss": torch.tensor(1.0),
                "train-image_rec_p16/video_perceptual_loss": torch.tensor(2.0),
                "train-image_rec_p16/video_i3d_gram_loss": torch.tensor(3.0),
                "train-image_rec_p16/video_i3d_feature_loss": torch.tensor(4.0),
                "train-image_rec_p16/logvar": torch.tensor(0.5),
                "train-image_rec_p16/logvar_max": torch.tensor(2.0),
                "train-image_rec_p16/logvar_min": torch.tensor(-1.0),
                "train-image_rec_p16/outlier_loss": torch.tensor(2.0),
                "train-image_rec_p16/outlier_group_count": torch.tensor(1.0),
                "train-image_rec_p16/latent_outlier_fraction": torch.tensor(0.25),
                "train-image_rec_p16/latent_outlier_margin_max": torch.tensor(3.0),
                "train-image_rec_p16/outlier_token_count": torch.tensor(4.0),
                "train-image_rec_p16/total_loss": torch.tensor(2.0),
                "train-image_rec_p16/collate_used_samples": torch.tensor(1.0),
            },
            "task_type": "image_rec_p16",
        }
        data_batch2 = {
            "coords": torch.zeros((8, 5), dtype=torch.int),
        }
        output_batch2 = {
            "loss_dict": {
                "train-image_rec_p16/rec_loss": torch.tensor(5.0),
                "train-image_rec_p16/video_perceptual_loss": torch.tensor(6.0),
                "train-image_rec_p16/video_i3d_gram_loss": torch.tensor(7.0),
                "train-image_rec_p16/video_i3d_feature_loss": torch.tensor(8.0),
                "train-image_rec_p16/logvar": torch.tensor(1.5),
                "train-image_rec_p16/logvar_max": torch.tensor(4.0),
                "train-image_rec_p16/logvar_min": torch.tensor(-3.0),
                "train-image_rec_p16/outlier_loss": torch.tensor(6.0),
                "train-image_rec_p16/outlier_group_count": torch.tensor(3.0),
                "train-image_rec_p16/latent_outlier_fraction": torch.tensor(0.5),
                "train-image_rec_p16/latent_outlier_margin_max": torch.tensor(5.0),
                "train-image_rec_p16/outlier_token_count": torch.tensor(8.0),
                "train-image_rec_p16/total_loss": torch.tensor(6.0),
                "train-image_rec_p16/collate_used_samples": torch.tensor(3.0),
            },
            "task_type": "image_rec_p16",
        }

        callback.on_training_step_batch_end(None, data_batch1, output_batch1, torch.tensor(2.0), iteration=9)
        callback.on_training_step_batch_end(None, data_batch2, output_batch2, torch.tensor(6.0), iteration=9)
        callback.on_training_step_end(None, data_batch2, output_batch2, torch.tensor(6.0), iteration=9)

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 9
            merged_logs.update(payload)

        assert merged_logs["train-image_rec_p16/rec_loss"] == pytest.approx((1.0 * 1.0 + 5.0 * 3.0) / 4.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/video_perceptual_loss"] == pytest.approx(
            (2.0 * 1.0 + 6.0 * 3.0) / 4.0,
            rel=1e-6,
        )
        assert merged_logs["train-image_rec_p16/video_i3d_gram_loss"] == pytest.approx(
            (3.0 * 1.0 + 7.0 * 3.0) / 4.0,
            rel=1e-6,
        )
        assert merged_logs["train-image_rec_p16/video_i3d_feature_loss"] == pytest.approx(
            (4.0 * 1.0 + 8.0 * 3.0) / 4.0,
            rel=1e-6,
        )
        assert merged_logs["train-image_rec_p16/logvar"] == pytest.approx((0.5 * 2.0 + 1.5 * 8.0) / 10.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/total_loss"] == pytest.approx(
            (2.0 + 6.0) / 2.0,
            rel=1e-6,
        )
        assert merged_logs["train-image_rec_p16/logvar_max"] == pytest.approx(4.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/logvar_min"] == pytest.approx(-3.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/outlier_loss"] == pytest.approx(
            (2.0 * 1.0 + 6.0 * 3.0) / 4.0,
            rel=1e-6,
        )
        assert merged_logs["train-image_rec_p16/latent_outlier_fraction"] == pytest.approx(
            (0.25 * 4.0 + 0.5 * 8.0) / 12.0,
            rel=1e-6,
        )
        assert merged_logs["train-image_rec_p16/latent_outlier_margin_max"] == pytest.approx(5.0, rel=1e-6)

    def test_callback_separates_throughput_by_task_type(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Caption/VQA and image/video recon throughput counters should not be conflated."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)
        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        callback._step_start_time = time.monotonic() - 1.0

        callback.on_training_step_batch_end(
            None,
            {},
            {
                "loss_dict": {
                    "train-image_caption_p16/itg_num_valid_tokens": torch.tensor(4.0),
                    "train-image_caption_p16/num_patches": torch.tensor(16.0),
                },
                "task_type": "image_caption_p16",
            },
            torch.tensor(1.0),
            iteration=11,
        )
        callback.on_training_step_batch_end(
            None,
            {},
            {
                "loss_dict": {
                    "train-image_vqa_p16/itg_num_valid_tokens": torch.tensor(6.0),
                    "train-image_vqa_p16/num_patches": torch.tensor(8.0),
                },
                "task_type": "image_vqa_p16",
            },
            torch.tensor(1.0),
            iteration=11,
        )
        callback.on_training_step_batch_end(
            None,
            {},
            {
                "loss_dict": {
                    "train-image_rec_p16/collate_used_samples": torch.tensor(2.0),
                },
                "task_type": "image_rec_p16",
            },
            torch.tensor(1.0),
            iteration=11,
        )
        final_output = {
            "loss_dict": {
                "train-video_rec_p16/collate_used_samples": torch.tensor(3.0),
            },
            "task_type": "video_rec_p16",
        }
        callback.on_training_step_batch_end(None, {}, final_output, torch.tensor(1.0), iteration=11)
        callback.on_training_step_end(None, {}, final_output, torch.tensor(1.0), iteration=11)

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 11
            merged_logs.update(payload)

        throughput_keys = {key for key in merged_logs if key.startswith("throughput/")}
        assert throughput_keys == {
            "throughput/step_time_sec",
            "throughput/step_time_sec_max_over_mean",
            "throughput/caption_tokens_per_sec",
            "throughput/caption_tokens_per_sec_per_gpu",
            "throughput/vqa_tokens_per_sec",
            "throughput/vqa_tokens_per_sec_per_gpu",
            "throughput/caption_image_patches_per_sec",
            "throughput/caption_image_patches_per_sec_per_gpu",
            "throughput/vqa_image_patches_per_sec",
            "throughput/vqa_image_patches_per_sec_per_gpu",
            "throughput/image_rec_samples_per_sec",
            "throughput/image_rec_samples_per_sec_per_gpu",
            "throughput/video_rec_samples_per_sec",
            "throughput/video_rec_samples_per_sec_per_gpu",
        }
        assert merged_logs["throughput/caption_tokens_per_sec"] > 0.0
        assert merged_logs["throughput/vqa_tokens_per_sec"] > 0.0
        assert not any(key.startswith("exposure/") for key in merged_logs)

    def test_callback_rejects_nonfinite_structured_loss(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A canary window cannot publish non-finite task loss evidence."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)
        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=False)
        output_batch = {
            "loss_dict": {
                "train-image_rec_p16/collate_used_samples": torch.tensor(1.0),
                "train-image_rec_p16/total_loss": torch.tensor(float("nan")),
            },
            "task_type": "image_rec_p16",
        }
        callback.on_training_step_batch_end(None, {}, output_batch, torch.tensor(float("nan")), iteration=1)

        with pytest.raises(RuntimeError, match="non-finite losses"):
            callback.on_training_step_end(None, {}, output_batch, torch.tensor(float("nan")), iteration=1)

    def test_callback_logs_compact_dataloader_straggler_metrics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Step throughput timing should include its measured dataloader time."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monotonic_values = iter([10.0, 10.25, 11.0])
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.time, "monotonic", lambda: next(monotonic_values))
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "get_world_size", lambda: 1)

        callback = MetricsLoggingCallback(log_interval=1, log_to_wandb=True)
        callback.on_before_dataloading(iteration=3)
        callback.on_after_dataloading(iteration=3)
        callback.on_training_step_end(None, {}, {"loss_dict": {}}, torch.tensor(1.0), iteration=3)

        merged_logs = {key: value for payload, _step in logged for key, value in payload.items()}
        throughput_keys = {key for key in merged_logs if key.startswith("throughput/")}
        assert throughput_keys == {
            "throughput/step_time_sec",
            "throughput/step_time_sec_max_over_mean",
            "throughput/dataloader_time_sec",
            "throughput/dataloader_time_sec_max_over_mean",
        }
        assert merged_logs["throughput/step_time_sec"] == pytest.approx(1.0)
        assert merged_logs["throughput/step_time_sec_max_over_mean"] == pytest.approx(1.0)
        assert merged_logs["throughput/dataloader_time_sec"] == pytest.approx(0.25)
        assert merged_logs["throughput/dataloader_time_sec_max_over_mean"] == pytest.approx(1.0)

    def test_callback_gathers_distributed_metric_keys_once_per_step(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Sum/max/min reductions should share one distributed key discovery pass."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import MetricsLoggingCallback

        gather_calls: list[set[str]] = []

        def _fake_all_gather_object(
            gathered_keys: list[set[str] | None],
            local_keys: set[str],
        ) -> None:
            gather_calls.append(set(local_keys))
            for index in range(len(gathered_keys)):
                gathered_keys[index] = set(local_keys)

        def _fake_all_reduce(tensor: torch.Tensor, op: Any | None = None) -> None:
            del tensor, op

        monkeypatch.setattr(callbacks_module.dist, "is_available", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(callbacks_module.dist, "all_gather_object", _fake_all_gather_object)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", _fake_all_reduce)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        callback = MetricsLoggingCallback(log_interval=100, log_to_wandb=False)
        callback._step_start_time = time.monotonic() - 1.0

        output_batch = {
            "loss_dict": {
                "train-image_rec_p16/rec_loss": torch.tensor(5.0),
                "train-image_rec_p16/logvar_max": torch.tensor(4.0),
                "train-image_rec_p16/logvar_min": torch.tensor(-3.0),
                "train-image_rec_p16/total_loss": torch.tensor(6.0),
                "train-image_rec_p16/collate_used_samples": torch.tensor(3.0),
            },
            "task_type": "image_rec_p16",
        }
        data_batch = {
            "coords": torch.zeros((8, 5), dtype=torch.int),
        }

        callback.on_training_step_batch_end(None, data_batch, output_batch, torch.tensor(6.0), iteration=1)
        callback.on_training_step_end(None, data_batch, output_batch, torch.tensor(6.0), iteration=1)

        assert len(gather_calls) == 1
        assert "metric_sum::train-image_rec_p16/rec_loss" in gather_calls[0]
        assert "train-image_rec_p16/logvar_max" in gather_calls[0]
        assert "train-image_rec_p16/logvar_min" in gather_calls[0]
        assert "throughput/step_time_sec" in gather_calls[0]

    @pytest.mark.L1
    def test_callback_distributed_gloo_smoke(self, tmp_path: Path) -> None:
        """Distributed callback aggregation should reduce weighted metrics across ranks."""
        world_size = 2
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        preflight_init = tmp_path / "callback_gloo_preflight"
        try:
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{preflight_init}",
                rank=0,
                world_size=1,
            )
            dist.destroy_process_group()
        except RuntimeError as exc:
            message = str(exc)
            if "Operation not permitted" in message or "Cannot resolve" in message:
                pytest.skip(f"gloo unavailable in this environment: {message}")
            raise

        init_file = tmp_path / "callback_dist_init"
        init_method = f"file://{init_file}"
        result_file = tmp_path / "callback_rank0_logs.pkl"

        ctx = mp.get_context("spawn")
        processes = [
            ctx.Process(
                target=_distributed_metrics_worker,
                args=(rank, world_size, init_method, str(result_file)),
            )
            for rank in range(world_size)
        ]

        try:
            for process in processes:
                process.start()

            for process in processes:
                process.join(timeout=60)
                assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"

            with open(result_file, "rb") as handle:
                logged = pickle.load(handle)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 13
            merged_logs.update(payload)

        assert merged_logs["train-image_caption_p16/itg_loss"] == pytest.approx(2.5, rel=1e-6)
        assert merged_logs["train-image_caption_p16/total_loss"] == pytest.approx(2.0, rel=1e-6)
        assert merged_logs["train-image_caption_p16/itg_token_accuracy"] == pytest.approx(0.25, rel=1e-6)
        assert merged_logs["train-image_caption_p16/itg_perplexity"] == pytest.approx(math.exp(2.5), rel=1e-6)
        assert merged_logs["train-image_rec_p16/rec_loss"] == pytest.approx(5.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/total_loss"] == pytest.approx(6.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/logvar"] == pytest.approx(1.5, rel=1e-6)
        assert merged_logs["train-image_rec_p16/logvar_max"] == pytest.approx(4.0, rel=1e-6)
        assert merged_logs["train-image_rec_p16/logvar_min"] == pytest.approx(-3.0, rel=1e-6)
        assert merged_logs["train/loss"] == pytest.approx(10.0 / 3.0, rel=1e-6)
        assert merged_logs["throughput/caption_tokens_per_sec"] > 0.0
        assert merged_logs["throughput/image_rec_samples_per_sec"] > 0.0
        assert merged_logs["throughput/step_time_sec"] == pytest.approx(2.0)
        assert merged_logs["throughput/step_time_sec_max_over_mean"] == pytest.approx(4.0 / 3.0)
        assert merged_logs["throughput/dataloader_time_sec"] == pytest.approx(1.5)
        assert merged_logs["throughput/dataloader_time_sec_max_over_mean"] == pytest.approx(1.5)

    @pytest.mark.L1
    def test_callback_distributed_windowed_gloo_smoke(self, tmp_path: Path) -> None:
        """Two ranks should defer and then exactly reduce a two-step window."""
        world_size = 2
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        preflight_init = tmp_path / "callback_windowed_gloo_preflight"
        try:
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{preflight_init}",
                rank=0,
                world_size=1,
            )
            dist.destroy_process_group()
        except RuntimeError as exc:
            message = str(exc)
            if "Operation not permitted" in message or "Cannot resolve" in message:
                pytest.skip(f"gloo unavailable in this environment: {message}")
            raise

        init_file = tmp_path / "callback_windowed_dist_init"
        result_file = tmp_path / "callback_windowed_rank0_logs.pkl"
        ctx = mp.get_context("spawn")
        processes = [
            ctx.Process(
                target=_distributed_windowed_metrics_worker,
                args=(rank, world_size, f"file://{init_file}", str(result_file)),
            )
            for rank in range(world_size)
        ]

        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=60)
                assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"

            with open(result_file, "rb") as handle:
                logged = pickle.load(handle)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)

        assert len(logged) == 1
        payload, step = logged[0]
        assert step == 2
        assert payload["train/loss"] == pytest.approx(3.0)
        assert payload["train-image_caption_p16/total_loss"] == pytest.approx(3.0)


@pytest.mark.L1
class TestTokenizerWandBCallback:
    """Tests for TokenizerWandBCallback."""

    def test_on_training_step_end_skips_direct_train_loss_logging(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test tokenizer W&B callback does not log misleading last-microbatch train/loss."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import TokenizerWandBCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        class _FakeTimer:
            @staticmethod
            def compute_average_results() -> dict[str, float]:
                return {"forward": 1.25}

            @staticmethod
            def reset() -> None:
                return None

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        callback = TokenizerWandBCallback()
        callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=1))
        callback.trainer = SimpleNamespace(training_timer=_FakeTimer())

        callback.on_training_step_end(
            model=None,
            data_batch={},
            output_batch={},
            loss=torch.tensor(0.123),
            iteration=5,
        )

        merged_logs: dict[str, float] = {}
        for payload, step in logged:
            assert step == 5
            merged_logs.update(payload)

        assert merged_logs["timer/forward"] == pytest.approx(1.25, rel=1e-6)
        assert merged_logs["iteration"] == 5
        assert "train/loss" not in merged_logs

    def test_on_before_optimizer_step_logs_main_lr_separately(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test tokenizer W&B callback does not report encoder LR as the main LR."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import TokenizerWandBCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        class _FakeScheduler:
            @staticmethod
            def get_last_lr() -> list[float]:
                return [1.0e-5, 3.0e-5, 1.0e-4]

        class _FakeGradScaler:
            @staticmethod
            def get_scale() -> float:
                return 128.0

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        callback = TokenizerWandBCallback()
        callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=10))

        callback.on_before_optimizer_step(
            model=None,
            optimizer=None,  # type: ignore[arg-type]
            scheduler=_FakeScheduler(),
            grad_scaler=_FakeGradScaler(),  # type: ignore[arg-type]
            iteration=20,
        )

        assert logged == [
            (
                {
                    "optim/lr": pytest.approx(1.0e-4, rel=1e-6),
                    "optim/grad_scale": pytest.approx(128.0, rel=1e-6),
                    "optim/encoder_lr": pytest.approx(1.0e-5, rel=1e-6),
                },
                20,
            )
        ]

    def test_validation_loss_skips_reconstruction_placeholders(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dummy reconstruction losses must not appear as a real zero validation loss."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import TokenizerWandBCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", lambda tensor, op=None: None)

        callback = TokenizerWandBCallback()
        callback._val_cache = {
            "loss": torch.tensor(0.0),  # []
            "sample_size": torch.tensor(0),  # []
            "exact_stats_expected": False,
        }
        callback.on_validation_step_end(
            model=None,
            data_batch={"feats": torch.zeros(3, 4)},  # [B,C]
            output_batch={"validation_loss_valid": False},  # type: ignore[dict-item]
            loss=torch.tensor(0.0),
            iteration=11,
        )
        callback.on_validation_end(model=None, iteration=11)

        assert logged == [({"val/loss_available": 0.0}, 11)]

    def test_validation_loss_logs_real_objectives(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A validation task with a real objective should retain mean loss logging."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import TokenizerWandBCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", lambda tensor, op=None: None)

        callback = TokenizerWandBCallback()
        callback._val_cache = {
            "loss": torch.tensor(0.0),  # []
            "sample_size": torch.tensor(0),  # []
            "exact_stats_expected": False,
        }
        callback.on_validation_step_end(
            model=None,
            data_batch={"feats": torch.zeros(2, 4)},  # [B,C]
            output_batch={},
            loss=torch.tensor(2.5),
            iteration=13,
        )
        callback.on_validation_end(model=None, iteration=13)

        assert logged == [({"val/loss_available": 1.0, "val/loss": pytest.approx(2.5)}, 13)]


@pytest.mark.L1
class TestEncoderLRLoggingCallback:
    """Tests for EncoderLRLoggingCallback."""

    def test_logs_current_iteration_without_step_shift(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test LR logs use the same step as the callback iteration."""
        from cosmos_framework.callbacks.tokenizer import uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import EncoderLRLoggingCallback

        logged: list[tuple[dict[str, float], int]] = []

        class _FakeWandb:
            run = object()

            @staticmethod
            def log(data: dict[str, float], step: int) -> None:
                logged.append((data, step))

        class _FakeScheduler:
            @staticmethod
            def get_last_lr() -> list[float]:
                return [2.0e-6, 2.0e-5]

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        callback = EncoderLRLoggingCallback(log_interval=50)
        callback.on_before_optimizer_step(
            model=None,
            optimizer=None,  # type: ignore[arg-type]
            scheduler=_FakeScheduler(),
            grad_scaler=None,  # type: ignore[arg-type]
            iteration=49,
        )
        assert logged == []

        callback.on_before_optimizer_step(
            model=None,
            optimizer=None,  # type: ignore[arg-type]
            scheduler=_FakeScheduler(),
            grad_scaler=None,  # type: ignore[arg-type]
            iteration=50,
        )

        assert logged == [
            ({"optim/lr": pytest.approx(2.0e-5, rel=1e-6)}, 50),
            ({"optim/encoder_lr": pytest.approx(2.0e-6, rel=1e-6)}, 50),
        ]


@pytest.mark.L1
class TestSampleVisualizationCallback:
    """Tests for SampleVisualizationCallback."""

    def test_callback_init(self):
        """Test callback initialization."""
        from cosmos_framework.callbacks.tokenizer.uniae import SampleVisualizationCallback

        callback = SampleVisualizationCallback(
            vis_interval=1000,
            log_every_n_samples=10,
            max_samples=2,
        )
        assert callback.vis_interval == 1000
        assert callback.sample_logger.log_every_n == 10
        assert callback.sample_logger.max_samples == 2

    def test_callback_skips_text_tasks(self):
        """Test callback skips text-only tasks."""
        from cosmos_framework.callbacks.tokenizer.uniae import SampleVisualizationCallback

        callback = SampleVisualizationCallback(vis_interval=1)

        model = None
        data_batch = {}
        output_batch = {
            "task_type": "image_text",
            "inputs": torch.randn(2, 3, 64, 64),
            "reconstructions": torch.randn(2, 3, 64, 64),
        }
        loss = torch.tensor(1.0)

        # Should not raise (skips image_text tasks)
        callback.on_training_step_end(model, data_batch, output_batch, loss, iteration=1)

    def test_callback_handles_missing_data(self):
        """Test callback handles missing inputs/reconstructions gracefully."""
        from cosmos_framework.callbacks.tokenizer.uniae import SampleVisualizationCallback

        callback = SampleVisualizationCallback(vis_interval=1)

        model = None
        data_batch = {}
        output_batch = {
            "task_type": "image_rec",
            "inputs": None,
            "reconstructions": None,
        }
        loss = torch.tensor(1.0)

        # Should not raise
        callback.on_training_step_end(model, data_batch, output_batch, loss, iteration=1)


@pytest.mark.L1
class TestGradientClippingCallback:
    """Tests for AMP-aware global gradient clipping."""

    def test_unscales_before_global_norm_clipping(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The callback must clip unscaled accumulated gradients exactly once."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientClippingCallback
        from cosmos_framework.callbacks.tokenizer.uniae import training as training_callbacks

        events: list[str] = []
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.tensor([[3.0, 4.0]])  # [1,2]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        class _GradScaler:
            @staticmethod
            def unscale_(unscaled_optimizer: torch.optim.Optimizer) -> None:
                assert unscaled_optimizer is optimizer
                events.append("unscale")

        original_clip_grad_norm = torch.nn.utils.clip_grad_norm_

        def _recording_clip_grad_norm(
            parameters: list[torch.nn.Parameter],
            max_norm: float,
        ) -> torch.Tensor:
            events.append("clip")
            return original_clip_grad_norm(parameters, max_norm)

        monkeypatch.setattr(training_callbacks.torch.nn.utils, "clip_grad_norm_", _recording_clip_grad_norm)
        callback = GradientClippingCallback(max_grad_norm=1.0)
        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=_GradScaler(),  # type: ignore[arg-type]
            iteration=0,
        )

        assert events == ["unscale", "clip"]
        assert torch.linalg.vector_norm(model.weight.grad) == pytest.approx(1.0)

    def test_unscale_remains_compatible_with_grad_scaler_step(self) -> None:
        """GradScaler.step must consume callback-unscaled gradients without unscaling twice."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientClippingCallback

        model = torch.nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        grad_scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
        inputs = torch.tensor([[1.0, 2.0]])  # [1,2]
        loss = model(inputs).square().sum()  # []
        grad_scaler.scale(loss).backward()

        callback = GradientClippingCallback(max_grad_norm=1.0)
        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=grad_scaler,
            iteration=0,
        )
        grad_scaler.step(optimizer)
        grad_scaler.update()

        assert grad_scaler.get_scale() == pytest.approx(8.0)

    def test_excluded_parameter_prefix_does_not_couple_gradient_norms(self) -> None:
        """A separately optimized adversary must not shrink decoder gradients."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientClippingCallback

        class _TrainingGraph(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decoder: torch.nn.Linear = torch.nn.Linear(2, 1, bias=False)
                self.video_adversary: torch.nn.Linear = torch.nn.Linear(2, 1, bias=False)

        graph = _TrainingGraph()
        graph.decoder.weight.grad = torch.tensor([[0.3, 0.4]])  # [1,2]
        graph.video_adversary.weight.grad = torch.tensor([[30.0, 40.0]])  # [1,2]
        optimizer = torch.optim.SGD(graph.parameters(), lr=0.1)

        class _GradScaler:
            @staticmethod
            def unscale_(unscaled_optimizer: torch.optim.Optimizer) -> None:
                assert unscaled_optimizer is optimizer

        callback = GradientClippingCallback(
            max_grad_norm=1.0,
            excluded_parameter_prefixes=("video_adversary.",),
        )
        callback.on_before_optimizer_step(
            graph,
            optimizer,
            scheduler=None,
            grad_scaler=_GradScaler(),  # type: ignore[arg-type]
            iteration=0,
        )

        assert torch.linalg.vector_norm(graph.decoder.weight.grad) == pytest.approx(0.5)
        assert torch.linalg.vector_norm(graph.video_adversary.weight.grad) == pytest.approx(50.0)


@pytest.mark.L1
class TestGradientMonitorCallback:
    """Tests for GradientMonitorCallback."""

    def test_callback_init(self):
        """Test callback initialization."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientMonitorCallback

        callback = GradientMonitorCallback(log_interval=500)
        assert callback.log_interval == 500

    def test_compute_grad_stats(self):
        """Test gradient statistics computation."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientMonitorCallback

        callback = GradientMonitorCallback(log_interval=1)

        # Create a simple model with gradients
        model = torch.nn.Linear(10, 5)
        x = torch.randn(2, 10)
        y = model(x)
        loss = y.sum()
        loss.backward()

        stats = callback._compute_grad_stats(model)
        assert "grad_norm" in stats
        assert "grad_max" in stats
        assert stats["grad_norm"] > 0
        assert stats["grad_max"] > 0

    def test_compute_grad_stats_no_grads(self):
        """Test gradient statistics with no gradients."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientMonitorCallback

        callback = GradientMonitorCallback(log_interval=1)

        # Model without gradients
        model = torch.nn.Linear(10, 5)

        stats = callback._compute_grad_stats(model)
        assert stats["grad_norm"] == 0.0
        assert stats["grad_max"] == 0.0

    def test_nonzero_rank_skips_gradient_reductions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only rank zero should launch diagnostic gradient reductions."""
        from cosmos_framework.callbacks.tokenizer.uniae import GradientMonitorCallback
        from cosmos_framework.callbacks.tokenizer.uniae import training as training_callbacks

        callback = GradientMonitorCallback(log_interval=1)
        monkeypatch.setattr(training_callbacks.distributed, "is_rank0", lambda: False)
        monkeypatch.setattr(
            callback,
            "_compute_grad_stats",
            lambda model: pytest.fail("nonzero rank computed gradient statistics"),
        )

        callback.on_before_optimizer_step(
            torch.nn.Linear(2, 1),
            optimizer=None,  # type: ignore[arg-type]
            scheduler=None,
            grad_scaler=None,  # type: ignore[arg-type]
            iteration=0,
        )

        assert callback._pending_grad_stats is None


@pytest.mark.L1
class TestCallbackImports:
    """Test callback module imports."""

    def test_public_exports_are_explicit(self) -> None:
        """The package should export owned callbacks without leaking dependencies."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module

        expected_callback_exports = {
            "CaptionVisualizationCallback",
            "CriticalWallTimingCallback",
            "DataLoaderStateCallback",
            "EncoderLRLoggingCallback",
            "GradientClippingCallback",
            "GradientMonitorCallback",
            "MetricsLoggingCallback",
            "OverallPerformanceCallback",
            "PackedSequenceProfileCallback",
            "SampleVisualizationCallback",
            "TokenizerWandBCallback",
            "ValidationMetricsCallback",
        }
        dependency_names = {"Any", "Path", "dist", "distributed", "logging", "sys", "time", "torch", "types", "wandb"}

        exported_names = set(callbacks_module.__all__)
        assert expected_callback_exports <= exported_names
        assert dependency_names.isdisjoint(exported_names)
        for callback_name in expected_callback_exports:
            assert getattr(callbacks_module, callback_name) is not None


@pytest.mark.L1
class TestValidationMetricsCallback:
    """Tests for validation metric aggregation."""

    def test_distributed_max_and_weighted_mean_real_gloo(self, tmp_path: Path) -> None:
        """Two ranks should jointly reduce remote-only maxima and weighted means."""
        world_size = 2
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        preflight_init = tmp_path / "validation_max_gloo_preflight"
        try:
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{preflight_init}",
                rank=0,
                world_size=1,
            )
            dist.destroy_process_group()
        except RuntimeError as exc:
            message = str(exc)
            if "Operation not permitted" in message or "Cannot resolve" in message:
                pytest.skip(f"gloo unavailable in this environment: {message}")
            raise

        init_file = tmp_path / "validation_max_dist_init"
        result_file = tmp_path / "validation_max_rank0.pkl"
        ctx = mp.get_context("spawn")
        processes = [
            ctx.Process(
                target=_distributed_validation_max_worker,
                args=(rank, world_size, f"file://{init_file}", str(result_file)),
            )
            for rank in range(world_size)
        ]

        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=60)
                assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
            with open(result_file, "rb") as handle:
                iteration, aggregated = pickle.load(handle)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)

        prefix = "val_recon/tokenbench_480p"
        assert iteration == 20
        assert aggregated[f"{prefix}/ordinary_metric"] == pytest.approx(11.0 / 5.0)
        assert aggregated[f"{prefix}/clean_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.25))
        assert aggregated[f"{prefix}/noise0p2_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.49))

    def test_wandb_payload_keeps_curated_robustness_section(self) -> None:
        """W&B should separate a compact robustness view while local summaries retain full detail."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_prefix = "val_recon/tokenbench_480p_fps16_full_e16_d16_s16_c0"
        robustness_metrics = {
            f"{task_prefix}/robustness_sample_count": 4.0,
            f"{task_prefix}/noise0p2_fullfield_tail_sensitivity_robustness_score": 75.0,
            f"{task_prefix}/clean_fullfield_block_mae_u8_max": 24.0,
            f"{task_prefix}/clean_fullfield_lowchroma_higherror_mae_gt30_chroma_lt8_block_fraction": 0.0,
            f"{task_prefix}/clean_fullfield_lowchroma_higherror_mae_gt30_chroma_lt8_max_temporal_recurrence_fraction": 0.0,
            f"{task_prefix}/latent_fullfield_signal_lowtail_to_median_ratio": 0.74,
            f"{task_prefix}/latent_fullfield_signal_min_to_median_ratio": 0.65,
            f"{task_prefix}/latent_fullfield_posterior_to_signal_tail_ratio": 0.002,
            f"{task_prefix}/latent_fullfield_low_signal_tail_max_recurrence_fraction": 0.25,
            f"{task_prefix}/noise0p2_fullfield_tail_robustness_score": 82.0,
            f"{task_prefix}/noise0p2_fullfield_blocktail1pct_psnr": 31.0,
            f"{task_prefix}/noise0p2_fullfield_blocktail1pct_drop_db": 0.86,
            f"{task_prefix}/clean_fullfield_blocktail1pct_psnr": 31.86,
        }
        aggregated = {**robustness_metrics, f"{task_prefix}/psnr": 35.0}

        callback = ValidationMetricsCallback(log_to_wandb=True, write_local_summary=True)
        payload = callback._wandb_validation_payload(aggregated)

        robustness_prefix = "val_robustness/tokenbench_480p_fps16_full_e16_d16_s16_c0"
        assert {key.removeprefix(f"{robustness_prefix}/") for key in payload if key.startswith(robustness_prefix)} == {
            "artifact/block_mae_u8_max",
            "artifact/lowchroma_severe_block_fraction",
            "artifact/lowchroma_severe_max_recurrence",
            "noise0p2/tail_sensitivity_score",
            "latent/signal_lowtail_to_median",
            "latent/signal_min_to_median",
            "latent/posterior_to_signal_tail",
            "latent/low_signal_max_recurrence",
        }
        assert not any(key.startswith(f"{task_prefix}/") and "fullfield" in key for key in payload)
        assert f"{task_prefix}/robustness_sample_count" not in payload
        assert payload[f"{task_prefix}/psnr"] == 35.0
        assert {key: aggregated[key] for key in robustness_metrics} == robustness_metrics

    def test_wandb_payload_keeps_only_overall_score_under_understanding_namespace(self) -> None:
        """W&B should keep one overall score per understanding task."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        aggregated = {
            "val_und/itg_loss": 2.0,
            "val_und/itg_token_accuracy": 0.5,
            "val_und/vlmeval/CountBenchQA/overall_score": 72.5,
            "val_und/vlmeval/CountBenchQA/num_samples": 8.0,
            "val_und/vlmeval/DocVQA_VAL/overall_score": 63.0,
            "val_und/vlmeval/DocVQA_VAL/score_validation_failed": 1.0,
            "val_recon/tokenbench/psnr": 35.0,
        }

        callback = ValidationMetricsCallback(log_to_wandb=True, write_local_summary=True)
        payload = callback._wandb_validation_payload(aggregated)

        assert payload == {
            "val_und/vlmeval/CountBenchQA/overall_score": 72.5,
            "val_und/vlmeval/DocVQA_VAL/overall_score": 63.0,
            "val_recon/tokenbench/psnr": 35.0,
        }
        assert aggregated["val_und/itg_loss"] == 2.0
        assert aggregated["val_und/vlmeval/CountBenchQA/num_samples"] == 8.0

    def test_tokenbench_boundary_padding_settings_are_attached_to_tokenbench_batches(self) -> None:
        """Online TokenBench batches should carry boundary-padding settings into validation_step."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_tokenbench_online_pad_frames=1,
            validation_tokenbench_online_encode_chunk_size_before_padding=14,
            validation_tokenbench_online_pixel_trim=True,
        )

        tokenbench_batch = {"task_type": "tokenbench_video_rec_480p_fps16_full_e16_d16_s16_c0"}
        callback.on_validation_step_start(model=None, data=tokenbench_batch, iteration=5)

        assert tokenbench_batch["tokenbench_pad_frames"] == 1
        assert tokenbench_batch["tokenbench_encode_chunk_size_before_padding"] == 14
        assert tokenbench_batch["tokenbench_pixel_trim"] is True

        generic_batch = {
            "task_type": "video_rec_480_p16",
            "tokenbench_pad_frames": 1,
            "tokenbench_encode_chunk_size_before_padding": 14,
            "tokenbench_pixel_trim": True,
        }
        callback.on_validation_step_start(model=None, data=generic_batch, iteration=5)

        assert "tokenbench_pad_frames" not in generic_batch
        assert "tokenbench_encode_chunk_size_before_padding" not in generic_batch
        assert "tokenbench_pixel_trim" not in generic_batch

    def test_scalar_metrics_log_mean_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Scalar validation metrics should log only the aggregated mean."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()
                self.logged: list[tuple[dict[str, float], int]] = []

            def log(self, data: dict[str, float], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        callback = ValidationMetricsCallback(log_to_wandb=True)
        task_type = "tokenbench_video_rec_480p_fps16"

        for psnr in [31.0, 33.0, 35.0]:
            callback.on_validation_step_end(
                model=None,
                data_batch={},
                output_batch={"task_type": task_type, "metrics": {"psnr": psnr}},
                loss=torch.tensor(0.0),
                iteration=7,
            )

        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)
        callback.on_validation_end(model, iteration=7)

        assert len(fake_wandb.logged) == 1
        aggregated, step = fake_wandb.logged[0]
        assert step == 7
        assert aggregated[f"val_recon/{task_type}/psnr"] == pytest.approx(33.0)
        assert f"val_recon/{task_type}/psnr_std" not in aggregated

    def test_summary_metrics_log_video_weighted_mean_and_ignore_trace_values(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """TokenBench summary payloads should reduce by video count, not trace contents."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()
                self.logged: list[tuple[dict[str, float], int]] = []

            def log(self, data: dict[str, float], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        callback = ValidationMetricsCallback(log_to_wandb=True, write_local_summary=False)
        task_type = "tokenbench_video_rec_480p_fps16_full_e160_d160"

        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": ["video_a.mp4"]},
            output_batch={
                "task_type": task_type,
                "metrics": {
                    "psnr": {"sum": 30.0, "count": 1},
                    "ssim": {"sum": 0.80, "count": 1},
                    "lpips": {"sum": 0.20, "count": 1},
                },
                "trace_inputs": torch.zeros(4, 3, 8, 8),
                "trace_reconstructions": torch.ones(4, 3, 8, 8),
            },
            loss=torch.tensor(0.0),
            iteration=11,
        )
        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": ["video_b.mp4"]},
            output_batch={
                "task_type": task_type,
                "metrics": {
                    "psnr": {"sum": 40.0, "count": 1},
                    "ssim": {"sum": 0.90, "count": 1},
                    "lpips": {"sum": 0.10, "count": 1},
                },
                "trace_inputs": torch.full((4, 3, 8, 8), -1.0),
                "trace_reconstructions": torch.full((4, 3, 8, 8), 1.0),
            },
            loss=torch.tensor(0.0),
            iteration=11,
        )

        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=11)

        assert len(fake_wandb.logged) == 1
        aggregated, step = fake_wandb.logged[0]
        assert step == 11
        assert aggregated[f"val_recon/{task_type}/psnr"] == pytest.approx(35.0)
        assert aggregated[f"val_recon/{task_type}/ssim"] == pytest.approx(0.85)
        assert aggregated[f"val_recon/{task_type}/lpips"] == pytest.approx(0.15)

    def test_text_decoder_validation_perplexity_is_derived_from_aggregated_loss(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Validation perplexity should be exp of the token-weighted ITG loss."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()
                self.logged: list[tuple[dict[str, float], int]] = []

            def log(self, data: dict[str, float], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        callback = ValidationMetricsCallback(log_to_wandb=True, write_local_summary=True)
        callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
        task_type = "s4_vlm_image_vqa_guardrail"
        zero_loss = torch.tensor(0.0)  # []

        callback.on_validation_step_end(
            model=None,
            data_batch={},
            output_batch={
                "task_type": task_type,
                "metrics": {
                    "itg_loss": {"sum": 2.0, "count": 1.0},
                    "itg_token_accuracy": {"sum": 1.0, "count": 1.0},
                    "general_image_vqa/itg_loss": {"sum": 2.0, "count": 1.0},
                },
            },
            loss=zero_loss,
            iteration=17,
        )
        callback.on_validation_step_end(
            model=None,
            data_batch={},
            output_batch={
                "task_type": task_type,
                "metrics": {
                    "itg_loss": {"sum": 6.0, "count": 3.0},
                    "itg_token_accuracy": {"sum": 3.0, "count": 3.0},
                    "general_image_vqa/itg_loss": {"sum": 6.0, "count": 3.0},
                },
            },
            loss=zero_loss,
            iteration=17,
        )

        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=17)

        assert fake_wandb.logged == []
        latest_path = tmp_path / "autoresearch" / "online_validation" / "latest.json"
        aggregated = json.loads(latest_path.read_text(encoding="utf-8"))["metrics"]
        expected_loss = 2.0
        assert aggregated["val_und/itg_loss"] == pytest.approx(expected_loss)
        assert aggregated["val_und/itg_token_accuracy"] == pytest.approx(1.0)
        assert aggregated["val_und/itg_perplexity"] == pytest.approx(math.exp(expected_loss))
        assert aggregated[f"val_und/{task_type}/itg_loss"] == pytest.approx(expected_loss)
        assert aggregated[f"val_und/{task_type}/general_image_vqa/itg_perplexity"] == pytest.approx(
            math.exp(expected_loss)
        )

    def test_non_tokenbench_per_frame_traces_are_ignored(self) -> None:
        """Per-frame TokenBench trace logic should ignore non-TokenBench video tasks."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_per_frame_psnr_trace_tasks=["video_rec_720_p16"],
            validation_per_frame_psnr_trace_sample_keys={"video_rec_720_p16": "clip.mp4"},
            validation_per_frame_psnr_trace_display_names={"video_rec_720_p16": "clip"},
            validation_per_frame_psnr_min_frames=4,
        )

        callback.on_validation_start(model=None, dataloader_val=SimpleNamespace(), iteration=5)
        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": ["clip.mp4"]},
            output_batch={
                "task_type": "video_rec_720_p16",
                "metrics": {"psnr": 25.0},
                "trace_inputs": torch.zeros(4, 3, 8, 8),
                "trace_reconstructions": torch.ones(4, 3, 8, 8),
            },
            loss=torch.tensor(0.0),
            iteration=5,
        )

        assert callback._per_frame_psnr_traces == {}

    def test_writes_local_online_validation_summary(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Validation metrics should be mirrored into a local autoresearch summary artifact."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import (
            AUTORESEARCH_PRIMARY_METRIC_NAME,
            ValidationMetricsCallback,
        )

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()
                self.logged: list[tuple[dict[str, float], int]] = []

            def log(self, data: dict[str, float], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        callback = ValidationMetricsCallback(log_to_wandb=True, write_local_summary=True)
        callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))

        metrics_by_task = {
            "imagenet_image_rec": {"psnr": 30.0, "ssim": 0.85, "lpips": 0.08},
            "tokenbench_video_rec_480p_fps16": {"psnr": 39.0, "ssim": 0.977, "lpips": 0.033},
            "tokenbench_video_rec_720p_fps16": {"psnr": 39.5, "ssim": 0.98, "lpips": 0.026},
        }

        for task_type, metrics in metrics_by_task.items():
            callback.on_validation_step_end(
                model=None,
                data_batch={},
                output_batch={"task_type": task_type, "metrics": metrics},
                loss=torch.tensor(0.0),
                iteration=2000,
            )

        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)
        callback.on_validation_end(model, iteration=2000)

        latest_path = tmp_path / "autoresearch" / "online_validation" / "latest.json"
        history_path = tmp_path / "autoresearch" / "online_validation" / "history.jsonl"
        assert latest_path.exists()
        assert history_path.exists()

        payload = json.loads(latest_path.read_text(encoding="utf-8"))
        assert payload["summary_version"] == 3
        assert payload["iteration"] == 2000
        assert payload["primary_metric_name"] == AUTORESEARCH_PRIMARY_METRIC_NAME
        assert payload["primary_metric_direction"] == "higher"
        assert payload["missing_primary_metric_keys"] == []
        assert payload["metrics"]["val_recon/tokenbench_video_rec_480p_fps16/psnr"] == pytest.approx(39.0)

        expected_primary_metric = (
            1.8 * (10.0 * 39.0 + 100.0 * 0.977)
            + 1.0 * (10.0 * 39.5 + 100.0 * 0.98)
            + 0.8 * (10.0 * 30.0 + 100.0 * 0.85)
        )
        assert payload["primary_metric"] == pytest.approx(expected_primary_metric)
        history_entries = history_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(history_entries) == 1
        assert json.loads(history_entries[0])["primary_metric"] == pytest.approx(expected_primary_metric)

    def test_supports_custom_primary_metric_weights(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Validation summaries should honor custom primary-metric weights and names."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()
                self.logged: list[tuple[dict[str, float], int]] = []

            def log(self, data: dict[str, float], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        primary_metric_name = "autoresearch/composite_recon_score_dit_v1"
        primary_metric_weights = {
            "tokenbench_video_rec_240p_fps16_t96": 1.2,
            "tokenbench_video_rec_480p_fps16_t96": 1.8,
            "tokenbench_video_rec_720p_fps16_t64": 0.4,
            "imagenet_image_rec": 0.6,
            "val_und/vlmeval/CountBenchQA/overall_score": 2.0,
        }
        callback = ValidationMetricsCallback(
            log_to_wandb=True,
            write_local_summary=True,
            primary_metric_name=primary_metric_name,
            primary_metric_weights=primary_metric_weights,
        )
        callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))

        def fake_run_vlmeval_online_probe(_model: object, _iteration: int) -> dict[str, float]:
            return {"val_und/vlmeval/CountBenchQA/overall_score": 72.5}

        callback._run_vlmeval_online_probe = fake_run_vlmeval_online_probe

        metrics_by_task = {
            "imagenet_image_rec": {"psnr": 30.0, "ssim": 0.85, "lpips": 0.08},
            "tokenbench_video_rec_240p_fps16_t96": {"psnr": 37.0, "ssim": 0.968, "lpips": 0.029},
            "tokenbench_video_rec_480p_fps16_t96": {"psnr": 38.5, "ssim": 0.975, "lpips": 0.034},
            "tokenbench_video_rec_720p_fps16_t64": {"psnr": 39.2, "ssim": 0.979, "lpips": 0.026},
        }

        for task_type, metrics in metrics_by_task.items():
            callback.on_validation_step_end(
                model=None,
                data_batch={},
                output_batch={"task_type": task_type, "metrics": metrics},
                loss=torch.tensor(0.0),
                iteration=4000,
            )

        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)
        callback.on_validation_end(model, iteration=4000)

        aggregated, step = fake_wandb.logged[-1]
        expected_primary_metric = (
            +1.2 * (10.0 * 37.0 + 100.0 * 0.968)
            + 1.8 * (10.0 * 38.5 + 100.0 * 0.975)
            + 0.4 * (10.0 * 39.2 + 100.0 * 0.979)
            + 0.6 * (10.0 * 30.0 + 100.0 * 0.85)
            + 2.0 * 72.5
        )

        assert step == 4000
        assert aggregated[primary_metric_name] == pytest.approx(expected_primary_metric)

        latest_path = tmp_path / "autoresearch" / "online_validation" / "latest.json"
        payload = json.loads(latest_path.read_text(encoding="utf-8"))
        assert payload["primary_metric_name"] == primary_metric_name
        assert payload["primary_metric"] == pytest.approx(expected_primary_metric)
        assert payload["score_components"]["val_und/vlmeval/CountBenchQA/overall_score"] == pytest.approx(145.0)

    def test_validation_temporal_overrides_apply_and_restore(self) -> None:
        """Per-dataset validation temporal overrides should update and restore network settings."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        network = SimpleNamespace(
            num_sample_frames_batch_size=16,
            inference_num_sample_frames_batch_size=16,
            inference_num_sample_frames_stride=16,
            inference_kv_cache_size=0,
        )
        model = SimpleNamespace(network=network)
        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_temporal_overrides={
                "tokenbench_video_rec_240p_fps16_full_e64_d64": {
                    "encoder_batch_frames": 64,
                    "decoder_window_frames": 64,
                    "decoder_stride_frames": 64,
                    "decoder_cache_frames": 0,
                },
                "tokenbench_video_rec_240p_fps16_full_e160_d160": {
                    "encoder_batch_frames": 160,
                    "decoder_window_frames": 160,
                    "decoder_stride_frames": 160,
                    "decoder_cache_frames": 0,
                },
            },
        )

        callback.on_validation_start(model, dataloader_val=SimpleNamespace(), iteration=0)
        callback.on_validation_step_start(
            model,
            data={"task_type": "tokenbench_video_rec_240p_fps16_full_e64_d64"},
            iteration=0,
        )
        assert network.num_sample_frames_batch_size == 64
        assert network.inference_num_sample_frames_batch_size == 64
        assert network.inference_num_sample_frames_stride == 64
        assert network.inference_kv_cache_size == 0

        callback.on_validation_step_start(
            model,
            data={"task_type": "tokenbench_video_rec_240p_fps16_full_e160_d160"},
            iteration=0,
        )
        assert network.num_sample_frames_batch_size == 160
        assert network.inference_num_sample_frames_batch_size == 160
        assert network.inference_num_sample_frames_stride == 160
        assert network.inference_kv_cache_size == 0

        callback.on_validation_step_start(model, data={"task_type": "imagenet_image_rec"}, iteration=0)
        assert network.num_sample_frames_batch_size == 16
        assert network.inference_num_sample_frames_batch_size == 16
        assert network.inference_num_sample_frames_stride == 16
        assert network.inference_kv_cache_size == 0

        model.fid_metric = None
        model.fid_metric_discrete = None
        callback.on_validation_end(model, iteration=0)
        assert network.num_sample_frames_batch_size == 16
        assert network.inference_num_sample_frames_batch_size == 16
        assert network.inference_num_sample_frames_stride == 16
        assert network.inference_kv_cache_size == 0

    def test_logs_per_frame_psnr_trace_for_selected_validation_task(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Per-frame PSNR trace should be pinned to the configured validation sample key."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_type = "tokenbench_video_rec_480p_fps16_full_e160_d160"
        display_name = "480p_full_e160_d160"
        sample_key = "pinned_video.mp4"

        class _FakePlot:
            @staticmethod
            def line(table: object, x: str, y: str, title: str) -> dict[str, object]:
                return {"table": table, "x": x, "y": y, "title": title}

            @staticmethod
            def line_series(
                xs: list[list[int]],
                ys: list[list[float]],
                keys: list[str],
                title: str,
                xname: str,
            ) -> dict[str, object]:
                return {"xs": xs, "ys": ys, "keys": keys, "title": title, "xname": xname}

        class _FakeTable:
            def __init__(self, data: list[list[object]], columns: list[str]) -> None:
                self.data = data
                self.columns = columns

        class _FakeSummary:
            def __init__(self, stale_key: str) -> None:
                self._items: dict[str, object] = {stale_key: "stale"}

            def __delitem__(self, key: str) -> None:
                del self._items[key]

        class _FakeRun:
            def __init__(self) -> None:
                self.summary = _FakeSummary(f"val_trace/{display_name}/per_frame_psnr_table")

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = _FakeRun()
                self.logged: list[tuple[dict[str, object], int]] = []
                self.plot = _FakePlot()
                self.Table = _FakeTable

            def log(self, data: dict[str, object], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        callback = ValidationMetricsCallback(
            log_to_wandb=True,
            write_local_summary=False,
            validation_per_frame_psnr_trace_tasks=[task_type],
            validation_per_frame_psnr_trace_sample_keys={task_type: sample_key},
            validation_per_frame_psnr_trace_display_names={task_type: display_name},
            validation_per_frame_psnr_min_frames=4,
        )

        callback.on_validation_start(model=None, dataloader_val=SimpleNamespace(), iteration=10)
        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": ["other_video.mp4"]},
            output_batch={
                "task_type": task_type,
                "metrics": {"psnr": 29.0, "ssim": 0.89, "lpips": 0.11},
                "trace_inputs": torch.zeros(4, 3, 8, 8),
                "trace_reconstructions": torch.full((4, 3, 8, 8), 0.3),
            },
            loss=torch.tensor(0.0),
            iteration=10,
        )
        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": [sample_key]},
            output_batch={
                "task_type": task_type,
                "metrics": {"psnr": 30.0, "ssim": 0.9, "lpips": 0.1},
                "trace_inputs": torch.zeros(4, 3, 8, 8),
                "trace_reconstructions": torch.full((4, 3, 8, 8), 0.1),
            },
            loss=torch.tensor(0.0),
            iteration=10,
        )
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=10)

        callback.on_validation_start(model=None, dataloader_val=SimpleNamespace(), iteration=20)
        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": [sample_key]},
            output_batch={
                "task_type": task_type,
                "metrics": {"psnr": 31.0, "ssim": 0.91, "lpips": 0.09},
                "trace_inputs": torch.zeros(4, 3, 8, 8),
                "trace_reconstructions": torch.full((4, 3, 8, 8), 0.2),
            },
            loss=torch.tensor(0.0),
            iteration=20,
        )
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)

        assert len(fake_wandb.logged) == 4
        trace_payloads = [
            payload
            for payload, step in fake_wandb.logged
            if step == 20 and any(key.startswith(f"val_trace/{display_name}/") for key in payload)
        ]
        assert {next(iter(payload.keys())) for payload in trace_payloads} == {
            f"val_trace/{display_name}/per_frame_psnr",
        }
        plot = next(
            payload[f"val_trace/{display_name}/per_frame_psnr"]
            for payload in trace_payloads
            if f"val_trace/{display_name}/per_frame_psnr" in payload
        )
        assert plot["keys"] == ["iter_10", "iter_20"]
        assert plot["xname"] == "frame_idx"
        assert callback._per_frame_psnr_trace_history[display_name][10]["sample_key"] == sample_key
        assert callback._per_frame_psnr_trace_history[display_name][20]["sample_key"] == sample_key
        assert fake_wandb.run.summary._items == {}

    def test_logs_multiple_per_frame_psnr_traces_on_fixed_iteration_interval(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Multi-sample per-frame traces should log only on the configured validation interval."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_type = "tokenbench_video_rec_480p_fps16_full_e160_d160"
        sample_key_a = "bdd_trace.mp4"
        sample_key_b = "bridgev2_trace.mp4"
        display_name_a = "480p_bdd"
        display_name_b = "480p_bridgev2"

        class _FakePlot:
            @staticmethod
            def line(table: object, x: str, y: str, title: str) -> dict[str, object]:
                return {"table": table, "x": x, "y": y, "title": title}

            @staticmethod
            def line_series(
                xs: list[list[int]],
                ys: list[list[float]],
                keys: list[str],
                title: str,
                xname: str,
            ) -> dict[str, object]:
                return {"xs": xs, "ys": ys, "keys": keys, "title": title, "xname": xname}

        class _FakeSummary:
            def __init__(self) -> None:
                self._items: dict[str, object] = {}

            def __delitem__(self, key: str) -> None:
                del self._items[key]

        class _FakeRun:
            def __init__(self) -> None:
                self.summary = _FakeSummary()

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = _FakeRun()
                self.logged: list[tuple[dict[str, object], int]] = []
                self.plot = _FakePlot()

            def log(self, data: dict[str, object], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)

        callback = ValidationMetricsCallback(
            log_to_wandb=True,
            write_local_summary=False,
            validation_per_frame_psnr_trace_targets={
                task_type: {
                    sample_key_a: display_name_a,
                    sample_key_b: display_name_b,
                }
            },
            validation_per_frame_psnr_min_frames=0,
        )

        callback.on_validation_start(model=None, dataloader_val=SimpleNamespace(), iteration=10)
        callback.on_validation_step_end(
            model=None,
            data_batch={"__key__": [sample_key_a]},
            output_batch={
                "task_type": task_type,
                "metrics": {"psnr": 29.0},
                "trace_inputs": torch.zeros(4, 3, 8, 8),
                "trace_reconstructions": torch.full((4, 3, 8, 8), 0.1),
            },
            loss=torch.tensor(0.0),
            iteration=10,
        )
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=10)

        callback.on_validation_start(model=None, dataloader_val=SimpleNamespace(), iteration=20)
        for sample_key in (sample_key_a, sample_key_b):
            callback.on_validation_step_end(
                model=None,
                data_batch={"__key__": [sample_key]},
                output_batch={
                    "task_type": task_type,
                    "metrics": {"psnr": 30.0},
                    "trace_inputs": torch.zeros(4, 3, 8, 8),
                    "trace_reconstructions": torch.full((4, 3, 8, 8), 0.2),
                },
                loss=torch.tensor(0.0),
                iteration=20,
            )
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)

        logged_keys_at_step_10 = {
            next(iter(payload.keys()))
            for payload, step in fake_wandb.logged
            if step == 10 and any(key.startswith("val_trace/") for key in payload.keys())
        }
        assert logged_keys_at_step_10 == {f"val_trace/{display_name_a}/per_frame_psnr"}

        logged_keys_at_step_20 = {
            next(iter(payload.keys()))
            for payload, step in fake_wandb.logged
            if step == 20 and any(key.startswith("val_trace/") for key in payload.keys())
        }
        assert logged_keys_at_step_20 == {
            f"val_trace/{display_name_a}/per_frame_psnr",
            f"val_trace/{display_name_b}/per_frame_psnr",
        }
        assert callback._per_frame_psnr_trace_history[display_name_a][10]["sample_key"] == sample_key_a
        assert callback._per_frame_psnr_trace_history[display_name_a][20]["sample_key"] == sample_key_a
        assert callback._per_frame_psnr_trace_history[display_name_b][20]["sample_key"] == sample_key_b

    def test_auto_populates_tokenbench_trace_targets_from_dataloader_metadata(
        self,
    ) -> None:
        """Empty trace-target maps should resolve all TokenBench metadata by default."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_type = "tokenbench_video_rec_480p_fps16_full_e192_d192"
        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_per_frame_psnr_trace_targets={task_type: {}},
        )

        dataloader_val = SimpleNamespace(
            dataloaders={
                task_type: SimpleNamespace(
                    tokenbench_family_trace_sample_keys={
                        "bdd": "bdd_best.mp4",
                        "bridgev2": "bridgev2_best.mp4",
                    }
                )
            }
        )

        callback.on_validation_start(model=None, dataloader_val=dataloader_val, iteration=0)

        assert callback.validation_per_frame_psnr_trace_targets[task_type] == {
            "bdd_best.mp4": "480p_fps16_full_e192_d192_bdd",
            "bridgev2_best.mp4": "480p_fps16_full_e192_d192_bridgev2",
        }

    def test_auto_populates_tokenbench_trace_targets_can_disable_auto_targets(
        self,
    ) -> None:
        """A zero auto-target cap should leave empty dynamic trace targets empty."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_type = "tokenbench_video_rec_480p_fps16_full_e192_d192"
        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_per_frame_psnr_trace_targets={task_type: {}},
            validation_per_frame_psnr_trace_max_auto_targets_per_task=0,
        )

        dataloader_val = SimpleNamespace(
            dataloaders={
                task_type: SimpleNamespace(
                    tokenbench_family_trace_sample_keys={
                        "bdd": "bdd_best.mp4",
                        "bridgev2": "bridgev2_best.mp4",
                    }
                )
            }
        )

        callback.on_validation_start(model=None, dataloader_val=dataloader_val, iteration=0)

        assert callback.validation_per_frame_psnr_trace_targets[task_type] == {}

    def test_auto_populates_tokenbench_trace_targets_can_cap_to_one_video(
        self,
    ) -> None:
        """Standard online eval should be able to keep only one TokenBench trace sample."""
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_type = "tokenbench_video_rec_480p_fps16_full_e192_d192"
        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_per_frame_psnr_trace_targets={task_type: {}},
            validation_per_frame_psnr_trace_max_auto_targets_per_task=1,
        )

        dataloader_val = SimpleNamespace(
            dataloaders={
                task_type: SimpleNamespace(
                    tokenbench_family_trace_sample_keys={
                        "bdd": "bdd_best.mp4",
                        "bridgev2": "bridgev2_best.mp4",
                    }
                )
            }
        )

        callback.on_validation_start(model=None, dataloader_val=dataloader_val, iteration=0)

        assert callback.validation_per_frame_psnr_trace_targets[task_type] == {
            "bdd_best.mp4": "480p_fps16_full_e192_d192_bdd",
        }

    def test_validation_end_gathers_per_frame_traces_across_ranks(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Rank 0 should merge remote PSNR and LPIPS traces before logging overlays."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        task_type = "tokenbench_video_rec_480p_fps16_full_e192_d192"

        class _FakePlot:
            @staticmethod
            def line_series(
                xs: list[list[int]],
                ys: list[list[float]],
                keys: list[str],
                title: str,
                xname: str,
            ) -> dict[str, object]:
                return {"xs": xs, "ys": ys, "keys": keys, "title": title, "xname": xname}

        class _FakeRun:
            def __init__(self) -> None:
                self.summary: dict[str, object] = {}

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = _FakeRun()
                self.logged: list[tuple[dict[str, object], int]] = []
                self.plot = _FakePlot()

            def log(self, data: dict[str, object], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", lambda tensor, op=None: None)
        monkeypatch.setattr(callbacks_module.dist, "barrier", lambda: None)

        remote_trace = {
            "480p_bridgev2": {
                "task_type": task_type,
                "sample_key": "bridgev2_trace.mp4",
                "num_frames": 4,
                "psnr_values": [30.0, 31.0, 32.0, 33.0],
                "lpips_values": [0.10, 0.09, 0.08, 0.07],
            }
        }

        def fake_all_gather_object(output_list: list[object], input_obj: object) -> None:
            if isinstance(input_obj, set):
                output_list[0] = input_obj
                output_list[1] = input_obj
                return
            if isinstance(input_obj, dict):
                output_list[0] = input_obj
                output_list[1] = remote_trace
                return
            raise AssertionError(f"Unexpected all_gather_object payload: {type(input_obj)}")

        monkeypatch.setattr(callbacks_module.dist, "all_gather_object", fake_all_gather_object)

        callback = ValidationMetricsCallback(
            log_to_wandb=True,
            write_local_summary=False,
            validation_per_frame_psnr_trace_targets={
                task_type: {"bdd_trace.mp4": "480p_bdd"},
            },
        )
        callback._metrics_accum = {
            task_type: {
                "psnr": [30.0],
            }
        }
        callback._per_frame_psnr_traces = {
            "480p_bdd": {
                "task_type": task_type,
                "sample_key": "bdd_trace.mp4",
                "num_frames": 4,
                "psnr_values": [40.0, 41.0, 42.0, 43.0],
                "lpips_values": [0.01, 0.02, 0.03, 0.04],
            }
        }

        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)

        logged_keys = {
            next(iter(payload.keys()))
            for payload, step in fake_wandb.logged
            if step == 20 and any(key.startswith("val_trace/") for key in payload.keys())
        }
        assert logged_keys == {
            "val_trace/480p_bdd/per_frame_psnr",
            "val_trace/480p_bdd/per_frame_lpips",
            "val_trace/480p_bridgev2/per_frame_psnr",
            "val_trace/480p_bridgev2/per_frame_lpips",
        }

    def test_activitynet_online_syncs_before_vlmeval_after_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ActivityNet failures should not let one rank enter VLMEval before the others."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        order: list[str] = []

        def fake_all_gather_object(output_list: list[object], input_obj: object) -> None:
            output_list[0] = input_obj

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            return None

        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(callbacks_module.dist, "all_gather_object", fake_all_gather_object)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(callbacks_module.dist, "barrier", lambda: order.append("barrier"))
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_activitynet_online_num_videos=1,
        )

        def fake_run_activitynet_online_probe(_model: object) -> tuple[dict[str, float], dict[str, Any]]:
            order.append("activitynet")
            raise RuntimeError("activitynet failure")

        def fake_run_vlmeval_online_probe(_model: object, _iteration: int) -> dict[str, float]:
            order.append("vlmeval")
            return {}

        callback._run_activitynet_online_probe = fake_run_activitynet_online_probe
        callback._run_vlmeval_online_probe = fake_run_vlmeval_online_probe

        callback.on_validation_end(model=SimpleNamespace(), iteration=20)

        assert order == ["activitynet", "barrier", "vlmeval"]

    def test_activitynet_online_strict_gate_raises_after_rank_sync(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Strict ActivityNet failures should stop every rank after the ordering barrier."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        order: list[str] = []

        def fake_all_gather_object(output_list: list[object], input_obj: object) -> None:
            output_list[0] = input_obj

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del tensor, op
            order.append("failure_sync")

        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(callbacks_module.dist, "all_gather_object", fake_all_gather_object)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(callbacks_module.dist, "barrier", lambda: order.append("barrier"))
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_activitynet_online_num_videos=1,
            validation_activitynet_online_fail_on_error=True,
        )

        def fake_run_activitynet_online_probe(_model: object) -> tuple[dict[str, float], dict[str, Any]]:
            order.append("activitynet")
            raise RuntimeError("activitynet failure")

        callback._run_activitynet_online_probe = fake_run_activitynet_online_probe

        with pytest.raises(RuntimeError, match="ActivityNet online probe failed: RuntimeError: activitynet failure"):
            callback.on_validation_end(model=SimpleNamespace(), iteration=20)

        assert order == ["activitynet", "barrier", "failure_sync"]

    def test_vlmeval_online_probe_logs_configured_metrics(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """VLMEval should expose only each task's overall score to W&B."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()
                self.logged: list[tuple[dict[str, float], int]] = []

            def log(self, data: dict[str, float], step: int) -> None:
                self.logged.append((data, step))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: False)

        vlmeval_calls: list[dict[str, object]] = []

        def fake_run_vlmeval_online_probe(**kwargs: object) -> dict[str, float]:
            vlmeval_calls.append(dict(kwargs))
            return {
                "val_und/vlmeval/CountBenchQA/overall_score": 72.5,
                "val_und/vlmeval/CountBenchQA/num_samples": 8.0,
                "val_und/vlmeval/CountBenchQA/failed": 0.0,
                "val_und/vlmeval/CountBenchQA/configured_max_new_tokens": 512.0,
                "val_und/vlmeval/CountBenchQA/max_new_tokens": 128.0,
                "val_und/vlmeval/CountBenchQA/effective_max_new_tokens_min": 128.0,
                "val_und/vlmeval/CountBenchQA/effective_max_new_tokens_max": 128.0,
                "val_und/vlmeval/CountBenchQA/generated_tokens_mean": 24.0,
                "val_und/vlmeval/CountBenchQA/eval_seconds_per_sample_no_prepare": 0.375,
                "val_und/vlmeval/CountBenchQA/eval_seconds_no_prepare": 3.0,
            }

        monkeypatch.setattr(vlmeval_online_module, "run_vlmeval_online_probe", fake_run_vlmeval_online_probe)

        callback = ValidationMetricsCallback(
            log_to_wandb=True,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=10,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA", "max_samples": 8}],
            validation_vlmeval_online_work_dir=str(tmp_path / "vlmeval"),
            validation_vlmeval_online_vlmevalkit_path="/tmp/vlmeval-metric/submodules/vlmevalkit",
            validation_vlmeval_online_max_new_tokens=64,
            validation_vlmeval_online_answer_postprocess="cosmos_reason2",
            validation_vlmeval_online_thinking_mode="on",
            validation_vlmeval_online_system_prompt="Shared train and evaluation prompt.",
            validation_vlmeval_online_video_max_frames=32,
            validation_vlmeval_online_video_max_pixels=2_500_000,
            validation_vlmeval_online_video_sampling_mode="s4_plain_video",
            validation_vlmeval_online_plain_video_target_fps=4.0,
            validation_vlmeval_online_plain_video_max_video_token_length=12_288,
            validation_vlmeval_online_plain_video_min_fps_thres=2,
            validation_vlmeval_online_vlmeval_metric_root="/tmp/vlmeval-metric",
            validation_vlmeval_online_cache_root="/tmp/vlmeval-cache",
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        callback.on_validation_end(model, iteration=20)

        assert len(vlmeval_calls) == 1
        assert vlmeval_calls[0]["benchmarks"] == [{"name": "CountBenchQA", "max_samples": 8}]
        assert vlmeval_calls[0]["work_dir"] == str(tmp_path / "vlmeval")
        assert vlmeval_calls[0]["vlmevalkit_path"] == "/tmp/vlmeval-metric/submodules/vlmevalkit"
        assert vlmeval_calls[0]["max_new_tokens"] == 64
        assert vlmeval_calls[0]["answer_postprocess"] == "cosmos_reason2"
        assert vlmeval_calls[0]["thinking_mode"] == "on"
        assert vlmeval_calls[0]["system_prompt"] == "Shared train and evaluation prompt."
        assert vlmeval_calls[0]["video_max_frames"] == 32
        assert vlmeval_calls[0]["video_max_pixels"] == 2_500_000
        assert vlmeval_calls[0]["video_sampling_mode"] == "s4_plain_video"
        assert vlmeval_calls[0]["plain_video_target_fps"] == 4.0
        assert vlmeval_calls[0]["plain_video_max_video_token_length"] == 12_288
        assert vlmeval_calls[0]["plain_video_min_fps_thres"] == 2
        assert vlmeval_calls[0]["vlmeval_metric_root"] == "/tmp/vlmeval-metric"
        assert vlmeval_calls[0]["cache_root"] == "/tmp/vlmeval-cache"
        assert vlmeval_calls[0]["use_vlmeval_metric_score_parser"] is True
        assert len(fake_wandb.logged) == 1
        logged_payload, step = fake_wandb.logged[0]
        assert step == 20
        assert logged_payload == {
            "val_und/vlmeval/CountBenchQA/overall_score": pytest.approx(72.5),
        }
        assert "val_und/vlmeval/CountBenchQA/num_samples" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/failed" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/configured_max_new_tokens" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/max_new_tokens" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/generated_tokens_mean" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/eval_seconds_per_sample_no_prepare" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/effective_max_new_tokens_min" not in logged_payload
        assert "val_und/vlmeval/CountBenchQA/effective_max_new_tokens_max" not in logged_payload

    def test_vlmeval_online_probe_runs_on_nonzero_rank_before_broadcast(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Distributed VLMEval online probing should enter the probe on every rank."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        probe_calls: list[dict[str, object]] = []
        broadcast_payloads: list[list[object]] = []

        def fake_run_vlmeval_online_probe(**kwargs: object) -> dict[str, float]:
            probe_calls.append(dict(kwargs))
            return {}

        def fake_broadcast_vlmeval_object_list(payload: list[object], *, src: int) -> None:
            assert src == 0
            broadcast_payloads.append(list(payload))
            payload[0] = {"val_und/vlmeval/CountBenchQA/overall_score": 72.5}
            payload[1] = None

        monkeypatch.setattr(vlmeval_online_module, "run_vlmeval_online_probe", fake_run_vlmeval_online_probe)
        monkeypatch.setattr(
            vlmeval_online_module,
            "broadcast_vlmeval_object_list",
            fake_broadcast_vlmeval_object_list,
        )
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: False)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_rank", lambda: 1)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda: 2)
        sync_tensors: list[torch.Tensor] = []

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:  # tensor: [2]
            del op
            sync_tensors.append(tensor.detach().cpu().clone())  # [2]

        monkeypatch.setattr(callbacks_module.dist, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(
            callbacks_module.dist,
            "all_gather_object",
            lambda output, payload: (_ for _ in ()).throw(
                AssertionError(f"VLMEval preflight should not use all_gather_object: {payload!r}")
            ),
        )

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=0,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        metrics = callback._run_vlmeval_online_probe(model, iteration=20)

        assert len(probe_calls) == 1
        assert [tensor.tolist() for tensor in sync_tensors] == [[0, -1], [0, -1]]
        assert broadcast_payloads == [[{}, None]]
        assert metrics == {"val_und/vlmeval/CountBenchQA/overall_score": pytest.approx(72.5)}

    def test_vlmeval_online_probe_synchronizes_remote_runtime_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A non-rank-0 probe failure must become the shared strict-gate result."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        broadcast_payloads: list[list[object]] = []
        all_reduce_calls = 0

        monkeypatch.setattr(
            vlmeval_online_module,
            "run_vlmeval_online_probe",
            lambda **kwargs: {"val_und/vlmeval/CountBenchQA/overall_score": 72.5},
        )
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_rank", lambda: 0)

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:  # tensor: [2]
            nonlocal all_reduce_calls
            del op
            all_reduce_calls += 1
            if all_reduce_calls == 2:
                tensor.copy_(torch.tensor([1, 1], dtype=tensor.dtype, device=tensor.device))  # [2]

        def fake_broadcast_vlmeval_object_list(payload: list[object], *, src: int) -> None:
            assert src == 0
            broadcast_payloads.append(list(payload))

        monkeypatch.setattr(callbacks_module.dist, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(
            vlmeval_online_module,
            "broadcast_vlmeval_object_list",
            fake_broadcast_vlmeval_object_list,
        )

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=0,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
            validation_vlmeval_online_fail_on_error=True,
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        with pytest.raises(RuntimeError, match="rank 1: VLMEval online probe failed on another rank"):
            callback._run_vlmeval_online_probe(model, iteration=20)

        assert all_reduce_calls == 2
        assert broadcast_payloads == [
            [
                {"val_und/vlmeval/CountBenchQA/overall_score": 72.5},
                "rank 1: VLMEval online probe failed on another rank",
            ]
        ]

    def test_vlmeval_online_probe_import_preflight_skips_probe_on_rank_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Distributed import preflight should keep all ranks out of the probe when any rank failed."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        def fail_if_called(**kwargs: object) -> dict[str, float]:
            del kwargs
            raise AssertionError("probe should not run after import preflight failure")

        broadcast_payloads: list[list[object]] = []
        warning_messages: list[str] = []
        monkeypatch.setattr(vlmeval_online_module, "run_vlmeval_online_probe", fail_if_called)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda: 2)

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:  # tensor: [2]
            del op
            remote_failure = torch.tensor([1, 1], dtype=tensor.dtype, device=tensor.device)  # [2]
            tensor.copy_(remote_failure)  # [2]

        monkeypatch.setattr(callbacks_module.dist, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(
            callbacks_module.dist,
            "all_gather_object",
            lambda output, payload: (_ for _ in ()).throw(
                AssertionError(f"VLMEval preflight should not use all_gather_object: {payload!r}")
            ),
        )
        monkeypatch.setattr(
            callbacks_module.dist,
            "broadcast_object_list",
            lambda payload, src: broadcast_payloads.append([list(payload), src]),
        )
        monkeypatch.setattr(
            callbacks_module.logging,
            "warning",
            lambda message: warning_messages.append(str(message)),
        )

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=0,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        metrics = callback._run_vlmeval_online_probe(model, iteration=20)

        assert metrics == {}
        assert broadcast_payloads
        assert broadcast_payloads[0][1] == 0
        assert "rank 1: VLMEval online import/setup failed on another rank" in warning_messages[0]

    def test_vlmeval_online_probe_val_start_policy_and_interval(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """VLMEval should skip val-start by default while allowing explicit checkpoint evaluation."""
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        vlmeval_calls: list[dict[str, object]] = []

        def fake_run_vlmeval_online_probe(**kwargs: object) -> dict[str, float]:
            vlmeval_calls.append(dict(kwargs))
            return {"val_und/vlmeval/CountBenchQA/overall_score": 72.5}

        monkeypatch.setattr(vlmeval_online_module, "run_vlmeval_online_probe", fake_run_vlmeval_online_probe)

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=10,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        callback.on_validation_end(model, iteration=0)
        callback.on_validation_end(model, iteration=15)
        callback.on_validation_end(model, iteration=10)

        assert [call["iteration"] for call in vlmeval_calls] == [10]

        run_at_start_callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_run_at_start=True,
            validation_vlmeval_online_interval=10,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
        )
        run_at_start_callback.on_validation_end(model, iteration=0)

        assert [call["iteration"] for call in vlmeval_calls] == [10, 0]

        resumed_start_callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_run_at_start=True,
            validation_vlmeval_online_interval=10,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
        )
        resumed_start_callback.trainer = SimpleNamespace(startup_validation_active=True)
        resumed_start_callback.on_validation_start(model, SimpleNamespace(), iteration=15)
        resumed_start_callback.on_validation_end(model, iteration=15)

        assert [call["iteration"] for call in vlmeval_calls] == [10, 0, 15]

    def test_vlmeval_online_probe_failure_is_warning(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """VLMEval online probe failures should be fail-soft by default."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        def fake_run_vlmeval_online_probe(**kwargs: object) -> dict[str, float]:
            del kwargs
            raise RuntimeError("missing vlmevalkit")

        warning_messages: list[str] = []
        monkeypatch.setattr(vlmeval_online_module, "run_vlmeval_online_probe", fake_run_vlmeval_online_probe)
        monkeypatch.setattr(callbacks_module.logging, "warning", lambda message: warning_messages.append(str(message)))

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=0,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        callback.on_validation_end(model, iteration=20)

        assert warning_messages == ["VLMEval online probe failed: RuntimeError: missing vlmevalkit"]

    def test_vlmeval_online_strict_gate_rejects_failed_benchmark_metric(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Strict startup validation should reject fail-soft benchmark result markers."""
        import cosmos_framework.evaluation.tokenizer.visual.vlmeval_online as vlmeval_online_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        def fake_run_vlmeval_online_probe(**kwargs: object) -> dict[str, float]:
            del kwargs
            return {"val_und/vlmeval/CountBenchQA/failed": 1.0}

        monkeypatch.setattr(vlmeval_online_module, "run_vlmeval_online_probe", fake_run_vlmeval_online_probe)
        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_vlmeval_online_enabled=True,
            validation_vlmeval_online_interval=0,
            validation_vlmeval_online_benchmarks=[{"name": "CountBenchQA"}],
            validation_vlmeval_online_fail_on_error=True,
        )
        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)

        with pytest.raises(RuntimeError, match="reported failed benchmarks"):
            callback.on_validation_end(model, iteration=20)

    def test_local_online_validation_summary_is_rank0_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Only rank 0 should write the local online validation summary artifact."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = object()

            def log(self, data: dict[str, float], step: int) -> None:
                del data, step

        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", _FakeWandb())
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: False)

        callback = ValidationMetricsCallback(log_to_wandb=True, write_local_summary=True)
        callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
        callback.on_validation_step_end(
            model=None,
            data_batch={},
            output_batch={"task_type": "imagenet_image_rec", "metrics": {"psnr": 30.0, "ssim": 0.85, "lpips": 0.08}},
            loss=torch.tensor(0.0),
            iteration=9,
        )

        model = SimpleNamespace(fid_metric=None, fid_metric_discrete=None)
        callback.on_validation_end(model, iteration=9)

        latest_path = tmp_path / "autoresearch" / "online_validation" / "latest.json"
        assert not latest_path.exists()


@pytest.mark.L1
class TestCaptionVisualizationCallback:
    """Tests for caption/VQA visualization callback."""

    def test_grounding_geometry_helpers_extract_and_draw(self) -> None:
        from PIL import Image  # noqa: I001

        from cosmos_framework.callbacks.tokenizer.uniae.visualization import (
            _draw_grounding_geometry_on_pil_image,
            _extract_grounding_boxes,
            _extract_grounding_points,
            _has_grounding_geometry,
        )

        grounding_text = """[{"bbox_2d": [100, 200, 900, 800], "point_2d": [0.5, 0.25]}]"""
        bbox_tag_text = "Recognize the text in the bounding box <bbox>535,691,675,750</bbox>"
        tuple_grounding_text = "(250, 300, 750, 900)"
        referring_region_text = "Please provide a short description for this region: [330, 0, 870, 980]."
        referring_point_text = "Please describe the object at point [500, 250]."

        assert _extract_grounding_boxes(grounding_text) == [(100.0, 200.0, 900.0, 800.0)]
        assert _extract_grounding_boxes(bbox_tag_text) == [(535.0, 691.0, 675.0, 750.0)]
        assert _extract_grounding_boxes(tuple_grounding_text) == [(250.0, 300.0, 750.0, 900.0)]
        assert _extract_grounding_boxes(referring_region_text) == [(330.0, 0.0, 870.0, 980.0)]
        assert _extract_grounding_points(grounding_text) == [(0.5, 0.25)]
        assert _extract_grounding_points(referring_point_text) == [(500.0, 250.0)]
        assert _has_grounding_geometry(grounding_text) is True
        assert _has_grounding_geometry(bbox_tag_text) is True
        assert _has_grounding_geometry(tuple_grounding_text) is True
        assert _has_grounding_geometry(referring_region_text) is True
        assert _has_grounding_geometry(referring_point_text) is True
        assert _has_grounding_geometry("plain answer") is False

        pil_img = Image.new("RGB", (100, 100), color=(255, 255, 255))
        drawn_img = _draw_grounding_geometry_on_pil_image(pil_img, grounding_text, color=(255, 0, 0))
        bbox_tag_drawn_img = _draw_grounding_geometry_on_pil_image(pil_img, bbox_tag_text, color=(255, 165, 0))
        tuple_drawn_img = _draw_grounding_geometry_on_pil_image(pil_img, tuple_grounding_text, color=(0, 255, 0))
        referring_region_drawn_img = _draw_grounding_geometry_on_pil_image(
            pil_img,
            referring_region_text,
            color=(255, 165, 0),
        )
        referring_point_drawn_img = _draw_grounding_geometry_on_pil_image(
            pil_img,
            referring_point_text,
            color=(255, 165, 0),
        )

        assert pil_img.getpixel((10, 20)) == (255, 255, 255)
        assert drawn_img.getpixel((10, 20)) == (255, 0, 0)
        assert drawn_img.getpixel((50, 25)) == (255, 0, 0)
        assert bbox_tag_drawn_img.getpixel((54, 69)) == (255, 165, 0)
        assert tuple_drawn_img.getpixel((25, 30)) == (0, 255, 0)
        assert referring_region_drawn_img.getpixel((33, 0)) == (255, 165, 0)
        assert referring_point_drawn_img.getpixel((50, 25)) == (255, 165, 0)

    def test_grounding_geometry_helpers_ignore_malformed_or_plain_text(self) -> None:
        from PIL import Image  # noqa: I001

        from cosmos_framework.callbacks.tokenizer.uniae.visualization import (
            _draw_grounding_geometry_on_pil_image,
            _extract_grounding_boxes,
            _extract_grounding_points,
            _has_grounding_geometry,
        )

        malformed_text = """{"bbox_2d": [100, 200, "bad"]"""
        plain_text = "The object is near the middle of the image."
        pil_img = Image.new("RGB", (32, 32), color=(255, 255, 255))

        assert _extract_grounding_boxes(malformed_text) == []
        assert _extract_grounding_points(malformed_text) == []
        assert _has_grounding_geometry(malformed_text) is False
        assert _has_grounding_geometry(plain_text) is False
        assert _draw_grounding_geometry_on_pil_image(pil_img, malformed_text) is pil_img
        assert _draw_grounding_geometry_on_pil_image(pil_img, plain_text) is pil_img

    def test_grounding_geometry_helpers_route_multi_image_and_question_fallback(self) -> None:
        """Image-N labels and the queried image should select the correct contact-sheet tile."""
        from PIL import Image  # noqa: I001

        from cosmos_framework.callbacks.tokenizer.uniae.visualization import (
            _draw_grounding_geometry_on_pil_images,
            _resolve_visual_reference_indices,
        )

        pil_images = [Image.new("RGB", (100, 100), color=(255, 255, 255)) for _ in range(2)]
        labeled_text = "Image-1: object [100, 200, 300, 400]\nImage-2: object [600, 500, 900, 800]"

        labeled_images = _draw_grounding_geometry_on_pil_images(
            pil_images,
            labeled_text,
            color=(255, 0, 0),
        )

        assert labeled_images[0].getpixel((10, 20)) == (255, 0, 0)
        assert labeled_images[0].getpixel((60, 50)) == (255, 255, 255)
        assert labeled_images[1].getpixel((60, 50)) == (255, 0, 0)
        question_indices = _resolve_visual_reference_indices("In Image-2, locate the microphone.", len(pil_images))
        fallback_images = _draw_grounding_geometry_on_pil_images(
            pil_images,
            "The microphone is at [400, 300, 700, 600].",
            color=(0, 128, 255),
            fallback_visual_indices=question_indices,
        )
        assert fallback_images[0].getpixel((40, 30)) == (255, 255, 255)
        assert fallback_images[1].getpixel((40, 30)) == (0, 128, 255)

    def test_contact_sheet_labels_use_visual_metadata_for_five_images(self) -> None:
        """Five independent images must not be mislabeled as video frames."""
        from cosmos_framework.callbacks.tokenizer.uniae.visualization import _is_frame_contact_sheet

        assert (
            _is_frame_contact_sheet(
                image_count=5,
                visual_text="Compare these pictures.",
                image_token_counts_by_visual=[10, 11, 12, 13, 14],
            )
            is False
        )
        assert (
            _is_frame_contact_sheet(
                image_count=5,
                visual_text="Describe this video.",
                image_token_counts_by_visual=[60],
            )
            is True
        )
        assert (
            _is_frame_contact_sheet(
                image_count=5,
                visual_text="<frame 3>: the object moves left.",
                image_token_counts_by_visual=[10, 11, 12, 13, 14],
            )
            is True
        )

    def test_trajectory_geometry_helpers_extract_and_draw_on_frame_sequence(self) -> None:
        from PIL import Image  # noqa: I001

        from cosmos_framework.callbacks.tokenizer.uniae.visualization import (
            _draw_trajectory_geometry_on_pil_images,
            _extract_trajectory_geometry,
            _has_trajectory_geometry,
        )

        trajectory_text = "<trajectory> <frame 2>: (100, 200), (500, 500), (900, 800) </trajectory>"
        pil_images = [Image.new("RGB", (100, 100), color=(255, 255, 255)) for _ in range(4)]

        assert _extract_trajectory_geometry(trajectory_text) == [(2, [(100.0, 200.0), (500.0, 500.0), (900.0, 800.0)])]
        assert _has_trajectory_geometry(trajectory_text) is True
        assert _has_trajectory_geometry("plain answer") is False

        drawn_images = _draw_trajectory_geometry_on_pil_images(
            pil_images,
            trajectory_text,
            color=(255, 0, 0),
        )

        assert pil_images[2].getpixel((10, 20)) == (255, 255, 255)
        assert drawn_images[0].getpixel((10, 20)) == (255, 255, 255)
        assert drawn_images[2].getpixel((10, 20)) == (255, 0, 0)
        assert drawn_images[2].getpixel((50, 50)) == (255, 0, 0)

    def test_reconstruct_pil_images_from_sparse_patches_uses_time_height_width_columns(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae.visualization import (
            _reconstruct_pil_images_from_sparse_patches,
        )

        red_patch = torch.tensor([1.0, -1.0, -1.0] * 4, dtype=torch.float32)  # [12]
        green_patch = torch.tensor([-1.0, 1.0, -1.0] * 4, dtype=torch.float32)  # [12]
        blue_patch = torch.tensor([-1.0, -1.0, 1.0] * 4, dtype=torch.float32)  # [12]
        white_patch = torch.ones(12, dtype=torch.float32)  # [12]
        feats = torch.stack([red_patch, green_patch, blue_patch, white_patch], dim=0)  # [4,12]
        coords = torch.tensor(
            [
                [0, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 1, 1, 0],
            ],
            dtype=torch.int,
        )  # [4,4]

        pil_images = _reconstruct_pil_images_from_sparse_patches(
            feats=feats,
            coords=coords,
            patch_size=(1, 2, 2),
        )

        assert len(pil_images) == 1
        assert pil_images[0].size == (4, 4)
        assert pil_images[0].getpixel((0, 0)) == (255, 0, 0)
        assert pil_images[0].getpixel((2, 0)) == (0, 255, 0)
        assert pil_images[0].getpixel((0, 2)) == (0, 0, 255)
        assert pil_images[0].getpixel((2, 2)) == (255, 255, 255)

    def test_reconstruct_pil_images_from_collated_sparse_patches_uses_segment_time_height_width(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae.visualization import (
            _reconstruct_pil_images_from_sparse_patches,
        )

        red_patch = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32)  # [3]
        green_patch = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32)  # [3]
        blue_patch = torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float32)  # [3]
        white_patch = torch.ones(3, dtype=torch.float32)  # [3]
        feats = torch.stack([red_patch, green_patch, blue_patch, white_patch], dim=0)  # [4,3]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int,
        )  # [4,5]

        pil_images = _reconstruct_pil_images_from_sparse_patches(
            feats=feats,
            coords=coords,
            patch_size=(1, 1, 1),
        )

        assert len(pil_images) == 1
        assert pil_images[0].size == (2, 2)
        assert pil_images[0].getpixel((0, 0)) == (255, 0, 0)
        assert pil_images[0].getpixel((1, 0)) == (0, 255, 0)
        assert pil_images[0].getpixel((0, 1)) == (0, 0, 255)
        assert pil_images[0].getpixel((1, 1)) == (255, 255, 255)

    def test_vqa_cache_trims_multiturn_ground_truth_to_first_answer(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae import CaptionVisualizationCallback

        callback = CaptionVisualizationCallback(vis_interval=1)
        data_batch = {
            "coords": torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                ],
                dtype=torch.int,
            ),
            "feats": torch.rand(2, 3),
            "text_inputs": torch.tensor(
                [
                    [
                        151644,
                        151652,
                        151655,
                        151653,
                        198,
                        101,
                        151645,
                        201,
                        202,
                        151645,
                        151644,
                        102,
                        151645,
                        203,
                        204,
                        151645,
                    ]
                ],
                dtype=torch.long,
            ),
            "text_targets": torch.tensor(
                [
                    [
                        -100,
                        -100,
                        -100,
                        -100,
                        -100,
                        -100,
                        -100,
                        201,
                        202,
                        151645,
                        -100,
                        -100,
                        -100,
                        203,
                        204,
                        151645,
                    ]
                ],
                dtype=torch.long,
            ),
        }

        callback.on_training_step_batch_end(
            model=None,
            data_batch=data_batch,
            output_batch={"task_type": "image_vqa"},
            loss=torch.tensor(0.0),
            iteration=1,
        )

        cached_entry = callback._cache["vqa"]
        assert cached_entry["question"] == [101]
        assert torch.equal(cached_entry["gt_tokens"], torch.tensor([201, 202, 151645], dtype=torch.long))

    def test_vqa_cache_extracts_nemotron_question_and_first_answer(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae import CaptionVisualizationCallback

        class _MockTokenizer:
            def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
                del token_ids, skip_special_tokens
                return (
                    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\nWhat color is the square?<|im_end|>\n"
                    "<|im_start|>assistant\n<think></think>"
                )

        class _MockTextDecoder:
            def __init__(self) -> None:
                self.spec = SimpleNamespace(family="nemotron_2b", eos_token_ids=(11,))

            def _ensure_caption_tokenizer(self) -> _MockTokenizer:
                return _MockTokenizer()

        model = SimpleNamespace(
            network=SimpleNamespace(
                text_decoder_wrapper=_MockTextDecoder(),
            )
        )

        callback = CaptionVisualizationCallback(vis_interval=1)
        data_batch = {
            "coords": torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                ],
                dtype=torch.int,
            ),
            "feats": torch.rand(2, 3),
            "text_inputs": torch.tensor([[1, 10, 20, 22, 21, 10, 13]], dtype=torch.long),
            "text_targets": torch.tensor([[-100, -100, -100, -100, 301, 302, 11]], dtype=torch.long),
        }

        callback.on_training_step_batch_end(
            model=model,
            data_batch=data_batch,
            output_batch={"task_type": "image_vqa"},
            loss=torch.tensor(0.0),
            iteration=1,
        )

        cached_entry = callback._cache["vqa"]
        assert cached_entry["question"] == "<image>\nWhat color is the square?"
        assert torch.equal(cached_entry["gt_tokens"], torch.tensor([301, 302, 11], dtype=torch.long))

    def test_vqa_cache_recovers_masked_nemotron_think_start_for_display(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae import CaptionVisualizationCallback

        class _MockTokenizer:
            _token_ids = {
                "<think>": 12,
                "</think>": 13,
            }

            def convert_tokens_to_ids(self, token: str) -> int:
                return self._token_ids[token]

            def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
                del token_ids, skip_special_tokens
                return (
                    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\nHow many?<|im_end|>\n"
                    "<|im_start|>assistant\n<think>"
                )

        class _MockTextDecoder:
            def __init__(self) -> None:
                self.spec = SimpleNamespace(family="nemotron_2b", eos_token_ids=(11,))

            def _ensure_caption_tokenizer(self) -> _MockTokenizer:
                return _MockTokenizer()

        model = SimpleNamespace(
            network=SimpleNamespace(
                text_decoder_wrapper=_MockTextDecoder(),
            )
        )

        callback = CaptionVisualizationCallback(vis_interval=1)
        data_batch = {
            "coords": torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                ],
                dtype=torch.int,
            ),  # [N,5]
            "feats": torch.rand(2, 3),  # [N,C]
            "text_inputs": torch.tensor([[1, 2, 12, 101, 102, 13, 201, 11]], dtype=torch.long),  # [B,S]
            "text_targets": torch.tensor(
                [[-100, -100, -100, 101, 102, 13, 201, 11]],
                dtype=torch.long,
            ),  # [B,S]
        }

        callback.on_training_step_batch_end(
            model=model,
            data_batch=data_batch,
            output_batch={"task_type": "image_vqa"},
            loss=torch.tensor(0.0),
            iteration=1,
        )

        cached_entry = callback._cache["vqa"]
        expected_display_tokens = torch.tensor([12, 101, 102, 13, 201, 11], dtype=torch.long)  # [S_display]
        assert torch.equal(cached_entry["gt_tokens"], expected_display_tokens)

    def test_vqa_cache_extracts_nemotron_question_without_tokenizer(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae import CaptionVisualizationCallback

        class _MockTextDecoder:
            def __init__(self) -> None:
                self.spec = SimpleNamespace(family="nemotron_2b", eos_token_ids=(11,))

            def _ensure_caption_tokenizer(self) -> None:
                raise RuntimeError("tokenizer unavailable")

        model = SimpleNamespace(
            network=SimpleNamespace(
                text_decoder_wrapper=_MockTextDecoder(),
            )
        )

        callback = CaptionVisualizationCallback(vis_interval=1)
        data_batch = {
            "coords": torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                ],
                dtype=torch.int,
            ),
            "feats": torch.rand(2, 3),
            "text_inputs": torch.tensor([[10, 20, 22, 21, 1010, 501, 502, 11, 10, 13]], dtype=torch.long),
            "text_targets": torch.tensor([[-100, -100, -100, -100, 601, 602, 11, -100, -100, -100]], dtype=torch.long),
        }

        callback.on_training_step_batch_end(
            model=model,
            data_batch=data_batch,
            output_batch={"task_type": "image_vqa"},
            loss=torch.tensor(0.0),
            iteration=1,
        )

        cached_entry = callback._cache["vqa"]
        assert cached_entry["question"] == [501, 502]
        assert torch.equal(cached_entry["gt_tokens"], torch.tensor([601, 602, 11], dtype=torch.long))

    def test_vqa_cache_keeps_packed_segment_metadata(self) -> None:
        from cosmos_framework.callbacks.tokenizer.uniae import CaptionVisualizationCallback

        callback = CaptionVisualizationCallback(vis_interval=1)
        data_batch = {
            "coords": torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [1, 0, 0, 1, 0],
                ],
                dtype=torch.int,
            ),  # [N,5]
            "feats": torch.rand(2, 3),  # [N,C]
            "text_inputs": torch.tensor([[10, 20, 22, 21, 1010, 501, 502, 11]], dtype=torch.long),  # [B,S]
            "text_targets": torch.tensor([[-100, -100, -100, -100, 601, 602, 11, -100]], dtype=torch.long),  # [B,S]
            "segment_ids": torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1]], dtype=torch.long),  # [B,S]
            "packed_sample_keys": [["first-key", "second-key"]],
            "packed_source_urls": [["gs://bucket/first.tar", "gs://bucket/second.tar"]],
            "packed_visual_media_types": [[["video", "video"], ["image"]]],
            "resolved_task_type": "image_vqa_p16",
        }

        callback.on_training_step_batch_end(
            model=None,
            data_batch=data_batch,
            output_batch={"task_type": "image_vqa"},
            loss=torch.tensor(0.0),
            iteration=1,
        )

        cached_entry = callback._cache["vqa"]
        assert cached_entry["task_type"] == "image_vqa"
        assert cached_entry["runtime_task_type"] == "image_vqa_p16"
        assert cached_entry["sample_key"] == "first-key"
        assert cached_entry["source_url"] == "gs://bucket/first.tar"
        assert cached_entry["visual_media_types"] == ["video", "video"]

    def test_vqa_visualization_uses_generate_answer_without_cached_tokenizer(self, monkeypatch):
        """Test first VQA vis uses answer generation even before tokenizer init."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module

        visualization_system_prompt = "Shared train, evaluation, and visualization prompt."
        callback = callbacks_module.CaptionVisualizationCallback(
            vis_interval=1,
            system_prompt=visualization_system_prompt,
        )
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
            ],
            dtype=torch.int,
        )  # [N,5]
        callback._cache = {
            "vqa": {
                "feats": torch.rand(2, 3),  # [N,C]
                "coords": coords,
                "task_type": "image_vqa",
                "runtime_task_type": "image_vqa_p16",
                "gt_tokens": None,
                "question": torch.tensor([11, 12], dtype=torch.long),
                "image_token_counts_by_visual": [1, 1],
                "visual_media_types": ["video", "video"],
                "sample_key": "source-key",
                "source_url": "gs://bucket/source.tar",
            }
        }

        class MockTokenizer:
            def decode(self, tokens: torch.Tensor, skip_special_tokens: bool = True) -> str:
                del tokens, skip_special_tokens
                return "In Image-2, describe the object at [330, 0, 870, 980]."

        class MockTextDecoder:
            def __init__(self) -> None:
                self.training = True
                self._caption_tokenizer = None
                self.answer_called = False
                self.caption_called = False
                self.answer_kwargs: dict[str, Any] = {}

            def eval(self) -> None:
                self.training = False

            def train(self, mode: bool) -> None:
                self.training = mode

            def _ensure_caption_tokenizer(self) -> MockTokenizer:
                self._caption_tokenizer = MockTokenizer()
                return self._caption_tokenizer

            def generate_answer(self, **kwargs: Any) -> str:
                self.answer_kwargs = dict(kwargs)
                self.answer_called = True
                return "answer"

            def generate_caption(self, **kwargs: Any) -> str:
                del kwargs
                self.caption_called = True
                return "caption"

        text_decoder = MockTextDecoder()

        class MockNetwork:
            patch_size = (1, 1, 1)

            def __init__(self, text_decoder_wrapper: MockTextDecoder) -> None:
                self.text_decoder_wrapper = text_decoder_wrapper
                self.num_sample_frames_batch_size = 2
                self.random_num_sample_frames_batch_sizes = [1, 2]
                self.encode_temporal_settings: tuple[int, list[int]] | None = None

            def encode(
                self,
                x: Any,
                normalize: bool = False,
                compute_image_feat: bool = False,
            ) -> tuple[None, None, SimpleNamespace]:
                del normalize, compute_image_feat
                self.encode_temporal_settings = (
                    self.num_sample_frames_batch_size,
                    list(self.random_num_sample_frames_batch_sizes),
                )
                return None, None, SimpleNamespace(feats=x.feats.float(), coords=x.coords)

        logged_payloads = []
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(
            callbacks_module,
            "wandb",
            SimpleNamespace(
                run=object(),
                Html=lambda html: html,
                log=lambda payload, step=None: logged_payloads.append((payload, step)),
            ),
        )

        class MockModel:
            def __init__(self, network: MockNetwork) -> None:
                self.network = network
                self.override_calls: list[tuple[str, int | None]] = []

            @contextmanager
            def _override_network_temporal_batch_sizes_for_task(
                self,
                task_type: str,
                iteration: int | None = None,
            ) -> Iterator[None]:
                self.override_calls.append((task_type, iteration))
                original_steady_size = self.network.num_sample_frames_batch_size
                original_random_sizes = self.network.random_num_sample_frames_batch_sizes
                self.network.num_sample_frames_batch_size = 1
                self.network.random_num_sample_frames_batch_sizes = [1]
                try:
                    yield
                finally:
                    self.network.num_sample_frames_batch_size = original_steady_size
                    self.network.random_num_sample_frames_batch_sizes = original_random_sizes

        network = MockNetwork(text_decoder)
        model = MockModel(network)
        callback.on_training_step_end(model, {}, {"task_type": "image_vqa"}, torch.tensor(0.0), iteration=1)

        assert model.override_calls == [("image_vqa_p16", 1)]
        assert network.encode_temporal_settings == (1, [1])
        assert network.num_sample_frames_batch_size == 2
        assert network.random_num_sample_frames_batch_sizes == [1, 2]
        assert text_decoder.answer_called is True
        assert text_decoder.caption_called is False
        assert text_decoder.answer_kwargs["image_token_counts_by_visual"] == [1, 1]
        assert text_decoder.answer_kwargs["visual_media_types"] == ["video", "video"]
        assert text_decoder.answer_kwargs["system_prompt"] == visualization_system_prompt
        assert logged_payloads, "Expected visualization output to be logged."
        assert "Input Images" in logged_payloads[0][0]["vis/vqa"]
        assert "Input Video" not in logged_payloads[0][0]["vis/vqa"]
        assert "orange = input region" in logged_payloads[0][0]["vis/vqa"]
        assert "source-key" in logged_payloads[0][0]["vis/vqa"]
        assert "gs://bucket/source.tar" in logged_payloads[0][0]["vis/vqa"]
        assert set(logged_payloads[0][0]) == {"vis/vqa"}
