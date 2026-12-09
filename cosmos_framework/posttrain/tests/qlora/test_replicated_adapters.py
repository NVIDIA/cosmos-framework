# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Two actual processes compare a replica update and DCP recovery with the union objective."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM, Objective, Reduction
from cosmos_framework.posttrain.checkpoint.adapter import load_adapter_weights, read_adapter_metadata
from cosmos_framework.posttrain.model.checkpoint import AdapterCheckpointCodec
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.utils.dist import rank_mean_count
from cosmos_framework.posttrain.utils.rank_state import collect_rank_state


def model(replicated):
    torch.manual_seed(19)
    net = torch.nn.Linear(3, 2)
    net.weight.requires_grad_(False)
    net._cosmos_adapter_parameters = {"bias": net.bias}
    net._cosmos_adapter_checkpoint_codec = AdapterCheckpointCodec(
        net, identity={"base": "fixture"}, replicated=replicated
    )
    net._cosmos_adapter_checkpoint_codec.bind_training_identity({"seed": 19})
    return net


def update_loss(net, rows):
    prediction = net(torch.stack(rows)).square()
    denom = rank_mean_count(prediction.numel(), prediction.device)
    loss = prediction.sum() / denom
    return loss, {OBJECTIVE_WEIGHT_SUM: denom}


def trainer(net):
    return LLMTrainer(
        net,
        Objective(update_loss, reduction=Reduction.TOKEN_SUM),
        torch.optim.AdamW([net.bias], lr=0.02),
        checkpoint_format="dcp",
        max_grad_norm=0.1,
    )


def run_rank(rank, directory, rows, expected):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{directory}/rendezvous")
    try:
        from types import SimpleNamespace

        from cosmos_framework.posttrain.entrypoints.action_common import preserved_evaluation
        from cosmos_framework.posttrain.utils.dist import broadcast_from_rank0

        def score():
            with preserved_evaluation(SimpleNamespace(net=local), 1234):
                torch.rand(1)
                return local.training

        local = model(True)
        rng = torch.get_rng_state()
        assert broadcast_from_rank0(score) is False
        assert local.training and torch.equal(torch.get_rng_state(), rng)
        shard = rows[:1] if rank == 0 else rows[1:]
        control = trainer(local)
        assert control.checkpoint_manager.hash_validation_contents
        codec = local._cosmos_adapter_checkpoint_codec
        previous = codec.metadata(control.opt)
        del previous["identity"]["training_contract"]["replicated_gradient_reduction"]
        with pytest.raises(ValueError, match="identity"):
            codec.validate_metadata(previous, control.opt, purpose="resume")
        codec.validate_metadata(previous, purpose="inference")
        frozen = local.weight.detach().clone()
        for _ in range(2):
            control.train(shard)
        torch.testing.assert_close(local.bias, expected)
        torch.testing.assert_close(local.weight, frozen, rtol=0, atol=0)
        path = str(Path(directory) / "checkpoints/iter_000002")
        torch.manual_seed(1234 + rank)
        control.save(path, data_state=collect_rank_state({"rank": rank, "next": 2}))
        control.finalize_checkpoints()
        expected_draw = torch.rand(2)
        control.train(shard)
        restored = trainer(model(True))
        restored.load(path)
        torch.testing.assert_close(torch.rand(2), expected_draw, rtol=0, atol=0)
        restored.train(shard)
        torch.testing.assert_close(restored._net().bias, local.bias, rtol=0, atol=0)
        for key, value in control.opt.state[local.bias].items():
            torch.testing.assert_close(restored.opt.state[restored._net().bias][key], value, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_two_ranks_unequal_counts_and_resume(tmp_path):
    rows = list(torch.arange(15, dtype=torch.float32).reshape(5, 3) / 7)
    net = model(False)
    reference = trainer(net)
    for _ in range(2):
        reference.train(rows)
    expected = net.bias.detach().clone()
    torch.multiprocessing.spawn(run_rank, args=(str(tmp_path), rows, expected), nprocs=2)
    path = str(tmp_path / "checkpoints/iter_000002")
    metadata = read_adapter_metadata(path)
    assert metadata["topology"] == {"strategy": "replicated", "world_size": 2}
    single = model(False)
    load_adapter_weights(path, single._cosmos_adapter_checkpoint_codec, manager=reference.checkpoint_manager)
    torch.testing.assert_close(single.bias, expected)
    with pytest.raises(ValueError, match="topology"):
        single._cosmos_adapter_checkpoint_codec.validate_metadata(metadata, trainer(single).opt, purpose="resume")


@pytest.mark.parametrize("world", [2, 4])
def test_uneven_epochs_match_unsharded_stream_and_restore(world):
    from cosmos_framework.posttrain.roles.env.cursor import IndexedCursor

    class Rows(list):
        def cursor_fingerprint(self):
            return "eleven"

    source = Rows(range(11))

    def cursors():
        return [
            IndexedCursor(source, shard_index=i, shard_count=world, continuous_shards=True, shuffle=True, seed=42)
            for i in range(world)
        ]

    reference = IndexedCursor(source, shuffle=True, seed=42)
    shards = cursors()
    for _ in range(9):
        assert [c.next_index() for c in shards] == [reference.next_index() for _ in range(world)]
    restored = cursors()
    for rank, cursor in enumerate(restored):
        cursor.load_state_dict(shards[rank].state_dict())
        assert cursor.consumed == 9
    for _ in range(7):
        assert [c.next_index() for c in restored] == [reference.next_index() for _ in range(world)]


def _check_rank_order(rank, path):
    from cosmos_framework.posttrain.model.quantization import replicated

    dist.init_process_group("gloo", init_method=f"file://{path}", world_size=4, rank=rank)
    try:
        replicated._BUCKET_BYTES = 32
        # The rank-ordered sum of these four FP32 numbers is 4. A reassociated
        # reduction can drop the 3 completely. Cross bucket and parameter boundaries.
        value = (1.0e20, -1.0e20, 1.0, 3.0)[rank]
        tensors = [torch.nn.Parameter(torch.ones(n)) for n in (3, 17, 2, 1)]
        for parameter in tensors[:2]:
            parameter.grad = torch.full_like(parameter, value)
        if rank == 1:
            tensors[2].grad = torch.full_like(tensors[2], 8)
        replicated.average_trainable_gradients(tensors)
        for parameter in tensors[:2]:
            assert torch.equal(parameter.grad, torch.ones_like(parameter))
        assert torch.equal(tensors[2].grad, torch.full_like(tensors[2], 2))
        assert tensors[3].grad is None
    finally:
        dist.destroy_process_group()


def test_rank_ordered_gradient_mean_across_bucket_boundaries(tmp_path):
    torch.multiprocessing.spawn(_check_rank_order, args=(str(tmp_path / "rendezvous"),), nprocs=4)


def test_replicated_action_validation_deadline(monkeypatch):
    from datetime import timedelta
    from unittest.mock import Mock

    from cosmos_framework.posttrain.entrypoints.action_common import single_process_group

    init, destroy = Mock(), Mock()
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", init)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.delenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", raising=False)
    with single_process_group():
        init.assert_called_once_with("nccl", timeout=timedelta(minutes=30))
    destroy.assert_called_once_with()
    monkeypatch.setenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "3600")
    with single_process_group():
        init.assert_called_with("nccl", timeout=timedelta(hours=1))
    monkeypatch.setenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "0")
    with pytest.raises(ValueError, match="TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"), single_process_group():
        pytest.fail("invalid collective deadline admitted")


def _publication_views_worker(rank, rendezvous):
    from types import SimpleNamespace

    from cosmos_framework.posttrain.roles.trainer.validation.publication import PublicationJournal
    from cosmos_framework.posttrain.roles.trainer.validation.state import ValidationState

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        # Each scenario starts with rank 1 seeing a different inventory on the same path.
        for scenario in ("stale peer", "persistent fork", "replaced writer", "different validation"):
            journal = PublicationJournal(
                ValidationState({"enabled": True, "split": rank if scenario == "different validation" else 0})
            )
            initial = "original" if rank == 0 else "other"
            second = {"stale peer": "original", "persistent fork": initial, "replaced writer": "new"}.get(scenario)
            generations = iter([initial, second])
            manager = SimpleNamespace(
                upload=False,
                store=SimpleNamespace(is_object_store=False),
                publication_identity=lambda path: {
                    "destination": {"kind": "local"},
                    "checkpoint_generation": next(generations),
                },
            )
            if scenario == "stale peer":
                assert journal._read_agreed_record("iter_000050", 50, manager, {})["step"] == 50
            else:
                error = {
                    "persistent fork": "differs across ranks",
                    "replaced writer": "generation changed on the publishing rank",
                    "different validation": "validation publication inputs differs across ranks",
                }[scenario]
                with pytest.raises(RuntimeError, match=error):
                    journal._read_agreed_record("iter_000050", 50, manager, {})
            assert journal.record is None
    finally:
        dist.destroy_process_group()


def test_shared_validation_publication_requires_every_rank_to_verify_the_original_generation(tmp_path):
    torch.multiprocessing.spawn(_publication_views_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_replica_publication_binds_large_shard_bytes_across_filesystem_views(tmp_path):
    import shutil

    from cosmos_framework.posttrain.checkpoint.manager import CheckpointManager

    first, peer = tmp_path / "writer", tmp_path / "peer"
    first.mkdir()
    for name in ("model", "optim", "trainer"):
        (first / f"{name}.pt").write_bytes(b"fixture")
    with (first / "model.pt").open("r+b") as f:
        f.truncate(5 * 1024 * 1024)
    shutil.copytree(first, peer)
    manager = CheckpointManager()
    assert manager.publication_identity(str(first)) != manager.publication_identity(str(peer))
    manager.hash_validation_contents = True
    original = manager.publication_identity(str(first))
    assert manager.publication_identity(str(peer)) == original
    with (peer / "model.pt").open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    assert manager.publication_identity(str(peer)) != original
    (peer / "model.pt").unlink()
    (peer / "model.pt").symlink_to(first / "model.pt")
    with pytest.raises(ValueError, match="regular file"):
        manager.publication_identity(str(peer))
