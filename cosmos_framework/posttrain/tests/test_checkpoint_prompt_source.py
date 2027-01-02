# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Checkpoint-consistent prompt continuation through real source and trainer bodies."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.algorithm.primitives.objective import Objective, Reduction
from cosmos_framework.posttrain.checkpoint.data import (
    require_saved_data,
    snapshot_replica_states,
    unpack_replica_states,
)
from cosmos_framework.posttrain.checkpoint.io import is_complete_iter_dir, write_component_files
from cosmos_framework.posttrain.checkpoint.manager import CheckpointManager
from cosmos_framework.posttrain.config.rl import DatasetConfig, GRPOConfig
from cosmos_framework.posttrain.control.validation import ValidationTrigger
from cosmos_framework.posttrain.roles.env.continuation import prepare_prompt_continuation
from cosmos_framework.posttrain.roles.env.cursor import CursorStateUnavailable
from cosmos_framework.posttrain.roles.env.dataset import DatasetEnv, TrainValidationEnv, map_prompt_items
from cosmos_framework.posttrain.roles.env.prompt import build_prompt_env
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group


class _Rows:
    def __init__(self) -> None:
        self.rng: random.Random = random.Random(19)

    def __len__(self) -> int:
        return 7

    def __getitem__(self, index: int) -> dict[str, str]:
        return {"question": f"row-{index}:{self.rng.random()}"}

    def cursor_fingerprint(self) -> str:
        return "checkpoint-fixture-seven-rows-v1"

    def cursor_state_dict(self) -> dict[str, Any]:
        return {"rng": self.rng.getstate()}

    def load_cursor_state_dict(self, state: dict[str, Any]) -> None:
        self.rng.setstate(state["rng"])


def _source(index: int = 0, count: int = 1) -> TrainValidationEnv:
    source = DatasetEnv(
        map_prompt_items(_Rows(), "question"),
        shuffle=True,
        seed=7,
        repeat=True,
        shard_index=index,
        shard_count=count,
        cursor_resume="strict",
    )
    return TrainValidationEnv(source, [{"prompt": "held-out"}], stream_fingerprint="held-out-v1")


def _objective(model: torch.nn.Module, batch: list[Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    del batch
    prediction = model(torch.ones(1, 2))  # [1,2]
    loss = prediction.square().mean()  # []
    return loss, {"train/loss": loss.detach()}  # []


def _trainer(checkpoint_format: str) -> LLMTrainer:
    torch.manual_seed(17)
    net = torch.nn.Linear(2, 2)
    return LLMTrainer(
        net,
        Objective(_objective, Reduction.MEAN),
        torch.optim.AdamW(net.parameters(), lr=0.01),
        n_mini=2,
        checkpoint_format=checkpoint_format,
        validation_normalizer=lambda identity: identity,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_r3_settings_follow_trainer_without_a_prompt_cursor(tmp_path: Path) -> None:
    settings = dict(r3_snapshot_target_group_only=True, r3_skip_decode_snapshot=False, engine_core_numa_affinity=False)
    for checkpoint_format in ("consolidated", "dcp"):
        trainer = _trainer(checkpoint_format)
        assert "single_turn_r3" not in trainer._trainer_state()
        trainer.single_turn_r3 = settings
        trainer.train([])
        trainer.train([])
        checkpoint = str(tmp_path / checkpoint_format / "iter_000002")
        trainer.save(checkpoint, publish=False)
        trainer.finalize_checkpoints()
        state = trainer.checkpoint_manager.load_component(checkpoint, "trainer")
        assert state is not None and state["single_turn_r3"] == settings
        assert not state["data_state_required"]
        assert trainer.checkpoint_manager.load_component(checkpoint, "data") is None
        assert _trainer(checkpoint_format).load(checkpoint) == 2


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("checkpoint_format", ["consolidated", "dcp"])
def test_prompt_cursor_checkpoint_round_trip_and_required_state(tmp_path: Path, checkpoint_format: str) -> None:
    source = _source()
    source.get_samples(11)  # Cross an epoch with source-local randomness and a validation wrapper.
    trainer = _trainer(checkpoint_format)
    trainer.configure_validation({"enabled": True})
    trainer.train([])
    trainer.train([])
    trainer.mark_validation_pending(2, frozenset({ValidationTrigger.PERIODIC}))
    checkpoint = str(tmp_path / "iter_000002")
    trainer.save(checkpoint, data_state=snapshot_replica_states(source), publish=False)
    trainer.finalize_checkpoints()
    trainer.complete_validation(2)
    trainer.save_validation_progress(checkpoint)
    trainer.finalize_checkpoints()
    expected = source.get_samples(4)

    restored_source = _source()
    rl = GRPOConfig(resume=checkpoint, data=DatasetConfig(cursor_resume="strict"))
    config = SimpleNamespace(rl=rl, job=SimpleNamespace(project="test", group="resume", name="source"))
    prepare_prompt_continuation(restored_source, config, rl, {})
    assert restored_source.get_samples(4) == expected
    assert restored_source.loaded_checkpoint_provenance() is not None
    restored = _trainer(checkpoint_format)
    assert restored.load(checkpoint) == 2
    restored.configure_validation({"enabled": True})
    assert restored._trainer_state()["data_state_required"] is True
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[name], value, rtol=0, atol=0)

    # Publication rewrote trainer.pt above: its required-source witness must survive that rewrite.
    (Path(checkpoint) / "data.pt").unlink()
    candidate = _trainer(checkpoint_format)
    before = deepcopy(candidate.model.state_dict())
    with pytest.raises(RuntimeError, match="missing required data state"):
        candidate.load(checkpoint)
    for name, value in before.items():
        torch.testing.assert_close(candidate.model.state_dict()[name], value, rtol=0, atol=0)
    assert not candidate.opt.state


@pytest.mark.L0
@pytest.mark.CPU
def test_mopd_checkpoint_restores_both_routing_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.config.mopd import MOPDConfig
    from cosmos_framework.posttrain.config.rl import GridConfig
    from cosmos_framework.posttrain.entrypoints.grpo import build_env
    from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle

    path = tmp_path / "train.jsonl"
    records = [{"prompt": f"q{i}", "domain": str(i % 2)} for i in range(12)]
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    data = DatasetConfig(
        path=str(path), prompt_column="prompt", metadata_columns=["domain"], cursor_resume="strict", shuffle=False
    )
    grid = GridConfig(backend="ray", shapes={"policy": [1, 8], "rollout": [2, 4]})
    config = SimpleNamespace(grid=grid, job=SimpleNamespace(project="test", group="resume", name="mopd"))

    def shard(index: int, resume: str = "off") -> Any:
        monkeypatch.setattr("cosmos_framework.posttrain.config.build.replica_coords", lambda: (index, 0))
        config.rl = MOPDConfig(data=data, resume=resume)
        return build_env(config.rl, config)

    sources = [shard(i) for i in range(2)]
    first = [row for source in sources for row in source.get_samples(2)]
    assert len({row.id for row in first}) == 4
    assert {row.representations["prompt"] for row in first} == {row["prompt"] for row in records[:4]}
    states = CollectiveHandle({(i, 0): source.state_dict() for i, source in enumerate(sources)}, (2, 1))
    trainer = _trainer("dcp")
    trainer.train([])
    trainer.train([])
    checkpoint = str(tmp_path / "iter_000002")
    trainer.save(
        checkpoint, data_state=snapshot_replica_states(SimpleNamespace(state_dict=lambda: states)), publish=False
    )
    trainer.finalize_checkpoints()
    for i, source in enumerate(sources):
        restored = shard(i, checkpoint).get_samples(2)
        assert restored == source.get_samples(2)
        assert [item.representations["dataset_row"]["domain"] for item in restored] == [str(i)] * 2
    config.grid = GridConfig(backend="ray", shapes={"policy": [1, 8], "rollout": [1, 8]})
    with pytest.raises(RuntimeError, match="checkpoint has 2 data replicas"):
        shard(0, checkpoint)


@pytest.mark.L0
@pytest.mark.CPU
def test_unequal_prompt_shard_inventory_preserves_next_rows() -> None:
    sources = [_source(0, 2), _source(1, 2)]
    for source, draws in zip(sources, (5, 9), strict=True):
        source.get_samples(draws)
    component = {"version": 1, "replica_count": 2, "states": dict(enumerate(s.state_dict() for s in sources))}
    states = unpack_replica_states(component)
    assert [state["emitted"] for state in states] == [5, 9]
    for index, state in enumerate(states):
        restored = _source(index, 2)
        assert restored.load_state_dict(state)
        assert restored.get_samples(4) == sources[index].get_samples(4)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("cursor_resume", ["auto", "strict"])
def test_jsonl_path_source_resumes_exactly_and_refuses_an_edited_file(tmp_path: Path, cursor_resume: str) -> None:
    path = tmp_path / "prompts.jsonl"
    checkpoint = str(tmp_path / "iter_000002")
    data = DatasetConfig(
        path=str(path),
        prompt_column="messages",
        response_column="answer",
        shuffle=True,
        cursor_resume=cursor_resume,
    )
    rl = GRPOConfig(resume=checkpoint, data=data)
    config = SimpleNamespace(rl=rl, job=SimpleNamespace(project="test", group="resume", name="jsonl"))

    def write(prefix: str) -> None:
        rows = ({"messages": f"{prefix}{index}", "answer": f"a{index}"} for index in range(7))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    write("q")
    original = build_prompt_env(GRPOConfig(data=data))
    original.get_samples(9)  # Cross an epoch of the seeded shuffle before the snapshot.
    trainer = _trainer("dcp")
    trainer.train([])
    trainer.train([])  # n_mini=2: two attempts complete one collected batch.
    trainer.save(checkpoint, data_state=snapshot_replica_states(original), publish=False)
    trainer.finalize_checkpoints()
    expected = original.get_samples(4)

    restored = build_prompt_env(GRPOConfig(data=data))
    prepare_prompt_continuation(restored, config, rl, {})
    assert restored.get_samples(4) == expected

    write("edited-")
    with pytest.raises((RuntimeError, ValueError), match="cursor_resume=off"):
        prepare_prompt_continuation(build_prompt_env(GRPOConfig(data=data)), config, rl, {})


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("shape", ["lines", "gzip", "array"])
def test_jsonl_fingerprint_hashes_exactly_the_parsed_bytes(tmp_path: Path, shape: str) -> None:
    import gzip
    import hashlib

    from cosmos_framework.posttrain.roles.env.dataset import jsonl_prompts

    # Larger than the read buffer, so whole-remainder reads reach the raw file's readall().
    rows = [{"messages": f"q{index}-{'x' * 40}"} for index in range(4000)]
    if shape == "array":
        # Pretty-printed: the parser reads the remainder after the opening "[" line in one call.
        payload = json.dumps(rows, indent=1).encode("utf-8")
    else:
        payload = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    if shape == "gzip":
        payload = gzip.compress(payload)
    path = tmp_path / "prompts.jsonl"
    path.write_bytes(payload)

    loaded = jsonl_prompts(str(path), "messages")
    assert [row["prompt"] for row in loaded] == [row["messages"] for row in rows]
    expected = f"jsonl-prompts-sha256={hashlib.sha256(payload).hexdigest()}|len={len(rows)}"
    assert loaded.cursor_fingerprint() == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_untracked_factory_or_mapper_cannot_claim_strict_prompt_resume() -> None:
    class UntrackedRows:
        def __init__(self) -> None:
            self.rows: _Rows = _Rows()

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, str]:
            return self.rows[index]

        def cursor_fingerprint(self) -> str:
            return self.rows.cursor_fingerprint()

    custom = map_prompt_items(UntrackedRows(), "question", source_identity="custom-prompt-sha256:fixture")
    mapped = map_prompt_items(_Rows(), "question", row_map=lambda row: row)
    for rows in (custom, mapped):
        assert DatasetEnv(rows, cursor_resume="auto").state_dict() is None
        with pytest.raises(CursorStateUnavailable):
            DatasetEnv(rows, cursor_resume="strict").state_dict()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("failure", ["not_callable", "none_state"])
def test_malformed_custom_cursor_hooks_fail_closed(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    rows = _Rows()
    if failure == "not_callable":
        monkeypatch.setattr(rows, "cursor_state_dict", 7)
        monkeypatch.setattr(rows, "load_cursor_state_dict", 7)
    else:
        monkeypatch.setattr(rows, "cursor_state_dict", lambda: None)
    mapped = map_prompt_items(rows, "question", source_identity="custom-prompt-sha256:fixture")
    with pytest.raises(ValueError, match="cursor"):
        DatasetEnv(mapped, cursor_resume="strict").state_dict()


def _data_requirement_failure_worker(rank: int, world: int, rendezvous: str, failure: str) -> None:
    import torch.distributed as dist

    init_gloo_process_group(rank, world, rendezvous)
    try:
        marker: Any = True
        if rank == 1:
            marker = "invalid" if failure == "malformed" else False
        with pytest.raises(RuntimeError, match="data requirement"):
            require_saved_data(CheckpointManager(), "unused", {"data_state_required": marker})
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("failure", ["malformed", "disagreement"])
def test_data_requirement_converges_before_conditional_component_read(tmp_path: Path, failure: str) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_data_requirement_failure_worker, args=(2, str(tmp_path / "rendezvous"), failure), nprocs=2, join=True)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("target", ["new", "existing"])
@pytest.mark.parametrize("failed_component", ["data", "trainer"])
def test_interrupted_source_save_never_publishes_trainer_witness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_component: str,
    target: str,
) -> None:
    import os

    previous = tmp_path / "iter_000002"
    partial = tmp_path / "iter_000004"
    components = {"model": {"weight": 1}, "trainer": {"iter": 2}, "data": {"cursor": 11}}
    write_component_files(str(previous), components)
    if target == "existing":
        # A retried save into a complete directory must not keep the earlier attempt's witness.
        write_component_files(str(partial), {"model": {"weight": 0}, "trainer": {"iter": 4}, "data": {"cursor": 7}})
        assert is_complete_iter_dir(str(partial))
    real_save = torch.save

    def interrupted_save(state: Any, target: Any, *args: Any, **kwargs: Any) -> None:
        filename = os.fspath(target) if isinstance(target, (str, os.PathLike)) else target.name
        if failed_component in os.path.basename(filename):
            raise OSError("injected write interruption")
        real_save(state, target, *args, **kwargs)

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="write interruption"):
        write_component_files(str(partial), components)
    assert not is_complete_iter_dir(str(partial))
    assert CheckpointManager().resolve_resume("auto", str(tmp_path)) == str(previous)
