# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Two-rank Gloo checks of MOPD normalization with unequal and empty shards."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("torch")

from cosmos_framework.posttrain.algorithm.mopd.objectives import make_mopd_objective  # noqa: E402
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM  # noqa: E402
from cosmos_framework.posttrain.tests.helpers import mopd_reduction as reference  # noqa: E402
from cosmos_framework.posttrain.tests.helpers.distributed import (  # noqa: E402
    init_gloo_process_group,
    run_spawned_ranks,
)


def _rank_worker(
    rank: int, world_size: int, rendezvous: str, queue: Any, name: str, shards: tuple[tuple[int, ...], ...]
) -> None:
    import torch.distributed as dist

    try:
        init_gloo_process_group(rank, world_size, rendezvous)
        model, packer = reference.tiny()
        batch = reference.batch(packer, name)
        objective = make_mopd_objective(packer, reference.OBJECTIVES[name], temperature=1.0)
        shard = [batch[index] for index in shards[rank]]
        loss, metrics = objective.fn(model, shard)
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)  # FSDP's gradient reduction
        distributed = reference.grads(model)
        model.zero_grad()
        reference.reference_loss(model, packer, batch, name).backward()
        reference.assert_grads_close(distributed, reference.grads(model))
        queue.put((rank, {"weight": float(metrics[OBJECTIVE_WEIGHT_SUM]), "n": int(metrics["opd_n"])}))
    except BaseException as error:  # noqa: BLE001 -- surfaced by run_spawned_ranks
        queue.put((rank, {"worker_error": repr(error)}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.parametrize("name", sorted(reference.OBJECTIVES))
def test_uneven_dp_shards_and_an_empty_rank_match_the_reference(name: str, tmp_path: Any) -> None:
    pytest.importorskip("transformers")
    # Uneven shards, then a rank whose only row is the empty completion (the zero-weight probe path).
    cases = ((((0, 1, 2), (3, 4)), {0: (2.0, 3), 1: (2.0, 1)}), (((0, 1, 2, 4), (3,)), {0: (2.0, 4), 1: (2.0, 0)}))
    for shards, expected in cases:
        results = run_spawned_ranks(
            _rank_worker,
            world_size=2,
            rendezvous_path=tmp_path / f"rendezvous-{name}-{len(shards[1])}",
            args=(name, shards),
            timeout_seconds=240.0,
            context=f"MOPD {name} DP reduction shards={shards}",
        )
        assert {rank: (result["weight"], result["n"]) for rank, result in results.items()} == expected
