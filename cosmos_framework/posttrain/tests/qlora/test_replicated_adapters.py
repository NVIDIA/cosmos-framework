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
        shard = rows[:1] if rank == 0 else rows[1:]
        local = model(True)
        control = trainer(local)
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
