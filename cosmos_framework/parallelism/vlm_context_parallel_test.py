# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU distributed checks for CP communication, packed loss and media ownership."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.multiprocessing.spawn import spawn

from cosmos_framework.model.reasoner.qwen35_caption import losses as ce
from cosmos_framework.parallelism.vlm_context_parallel import (
    context_parallel_router_mean,
    sequence_all_to_all,
    sequence_all_to_all_dtensor,
    shard_decoder_inputs,
    shard_text_batch,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _scalar_ce(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    # Replace only the CUDA CE kernel; the CP boundaries, collectives and scaling are real.
    return F.cross_entropy(F.linear(hidden, weight), labels, ignore_index=ignore_index, reduction="sum")


def _check_pack_plan_ce(
    hidden: torch.Tensor, weight: torch.Tensor, group: dist.ProcessGroup, backend: str
) -> None:  # hidden: [1,T,H], weight: [V,H]
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    length = hidden.shape[1]
    split = min(3, length - 1)
    boundaries = torch.tensor([0, split, length], dtype=torch.int32)  # [K+1]
    ids = torch.arange(length).unsqueeze(0)  # [1,T]
    # The final input can predict a token outside the row. The first shard may have no targets.
    targets = ids + 1  # [1,T]
    targets[:, 0] = -100
    packed = shard_text_batch(
        {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),  # [1,T]
            "labels": targets,
            "labels_are_next_token_targets": True,
            "position_ids": torch.cat((torch.arange(split), torch.arange(length - split))).expand(3, 1, -1),  # [3,1,T]
            "cu_seq_lens_q": boundaries,
            "cu_seq_lens_k": boundaries,
            "context_parallel_size": size,
        },
        group,
        position_axes=3,
    )
    width = length // size
    owned = slice(rank * width, (rank + 1) * width)
    torch.testing.assert_close(packed["labels"], targets[:, owned])
    head = weight.detach().requires_grad_()  # [V,H]
    dense_loss = F.cross_entropy(F.linear(hidden[0], head), targets[0])  # []
    (dense_head_grad,) = torch.autograd.grad(dense_loss, head)  # [V,H]
    with patch.object(ce, "_fused_linear_ce_sum", _scalar_ce):
        local_loss, stats = ce.fused_weighted_cross_entropy_loss(
            hidden[:, owned],
            packed["labels"],
            head,
            exponent=0,
            labels_are_next_token_targets=True,
            context_parallel_group=group,
            cu_seq_lens=boundaries,
            backend=backend,
        )
        (head_grad,) = torch.autograd.grad(local_loss, head)  # [V,H]
    loss_sum = local_loss.detach().clone()  # []
    counts = stats.per_sample_objective_denominator.clone()  # [K]
    for value in (loss_sum, head_grad, counts):
        dist.all_reduce(value, group=group)
    torch.testing.assert_close(loss_sum / size, dense_loss.detach())
    torch.testing.assert_close(head_grad / size, dense_head_grad)
    torch.testing.assert_close(counts, torch.tensor([split - 1, length - split]))


def _check_distributed_contract(rank: int, size: int, rendezvous: str, backend: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(917 + rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size, timeout=timedelta(seconds=60))
    group = dist.group.WORLD
    assert group is not None
    try:
        local_length = 16 // size
        local = (
            torch.arange(local_length * 8 * 2).reshape(1, local_length, 8, 2).float() + rank * 1000
        ).requires_grad_()
        exchanged = sequence_all_to_all(local, group, scatter_dim=2, gather_dim=1)
        expected_exchange = torch.cat(
            [
                (torch.arange(local_length * 8 * 2).reshape(1, local_length, 8, 2).float() + owner * 1000)[
                    :, :, rank * (8 // size) : (rank + 1) * (8 // size)
                ]
                for owner in range(size)
            ],
            dim=1,
        )
        torch.testing.assert_close(exchanged, expected_exchange)
        torch.testing.assert_close(sequence_all_to_all(exchanged, group, scatter_dim=1, gather_dim=2), local)
        exchanged.square().sum().backward()
        torch.testing.assert_close(local.grad, 2 * local.detach())

        if size == 2:
            # Match VFM's DTensor exchange under fullgraph compilation on both CP ranks.
            mesh = init_device_mesh("cpu", (size,))

            def exchange_then_sin(x: torch.Tensor) -> torch.Tensor:  # x: [B,T_cp,H,D], returns [B,T,H_cp,D]
                return sequence_all_to_all_dtensor(x, mesh, scatter_dim=2, gather_dim=1).sin()  # [B,T,H_cp,D]

            reference_local = local.detach().clone().requires_grad_()  # [B,T_cp,H,D]
            compiled_local = local.detach().clone().requires_grad_()  # [B,T_cp,H,D]
            reference_output = sequence_all_to_all(
                reference_local, group, scatter_dim=2, gather_dim=1
            ).sin()  # [B,T,H_cp,D]
            compiled_output = torch.compile(exchange_then_sin, backend="eager", fullgraph=True)(
                compiled_local
            )  # [B,T,H_cp,D]
            torch.testing.assert_close(compiled_output, reference_output)
            reference_output.sum().backward()
            compiled_output.sum().backward()
            torch.testing.assert_close(compiled_local.grad, reference_local.grad)

        labels = torch.tensor([[-100, 1, 2, -100, 4, 5, 6, 7, 8, 9, -100, -100, -100, -100, -100, -100]])
        mask = torch.tensor([[1] * 10 + [0] * 6])
        boundaries = torch.tensor([0, 3, 16], dtype=torch.int32)
        positions = torch.arange(16).reshape(1, 1, 16).expand(3, 1, 16)
        batch = shard_text_batch(
            {
                "input_ids": torch.arange(16).reshape(1, 16),
                "labels": labels,
                "attention_mask": mask,
                "position_ids": positions,
                "cu_seq_lens_q": boundaries,
                "cu_seq_lens_k": boundaries,
                "context_parallel_size": size,
            },
            group,
            position_axes=3,
        )
        section = slice(rank * local_length, (rank + 1) * local_length)
        shifted = torch.cat([labels[:, 1:], labels.new_full((1, 1), -100)], dim=1)
        torch.testing.assert_close(batch["labels"], shifted[:, section])
        torch.testing.assert_close(batch["position_ids"], positions[:, :, section])
        full_hidden = torch.sin(torch.arange(80).float()).reshape(1, 16, 5)
        full_weight = torch.cos(torch.arange(85).float()).reshape(17, 5)
        for length in (size, 16):
            _check_pack_plan_ce(full_hidden[:, :length], full_weight, group, backend)

        for exponent in (0.0, 0.5, 1.0):
            for recompute in (False, True):
                reference_hidden = full_hidden.clone().requires_grad_()
                reference_weight = full_weight.clone().requires_grad_()
                numerators, denominators = [], []
                for left, right in ((0, 3), (3, 16)):
                    targets = labels[0, left + 1 : right]
                    count = (targets != -100).sum().float()
                    numerators.append(
                        _scalar_ce(reference_hidden[0, left : right - 1], reference_weight, targets, -100)
                        / count.pow(exponent)
                    )
                    denominators.append(count.pow(1 - exponent))
                reference = torch.stack(numerators).sum() / torch.stack(denominators).sum()
                reference.backward()
                hidden = full_hidden[:, section].clone().requires_grad_()
                weight = full_weight.clone().requires_grad_()
                with patch.object(ce, "_fused_linear_ce_sum", _scalar_ce):
                    loss, stats = ce.fused_weighted_cross_entropy_loss(
                        hidden,
                        batch["labels"],
                        weight,
                        exponent=exponent,
                        context_parallel_group=group,
                        cu_seq_lens=boundaries,
                        recompute=recompute,
                        backend=backend,
                    )
                    loss.backward()
                averaged_loss = loss.detach().clone()
                dist.all_reduce(averaged_loss)
                torch.testing.assert_close(averaged_loss / size, reference.detach())
                assert hidden.grad is not None and reference_hidden.grad is not None and weight.grad is not None
                torch.testing.assert_close(hidden.grad / size, reference_hidden.grad[:, section], atol=2e-6, rtol=2e-5)
                dist.all_reduce(weight.grad)
                torch.testing.assert_close(weight.grad / size, reference_weight.grad, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(stats.global_objective_denominator, torch.stack(denominators).sum())

        visual = torch.zeros(1, 16, dtype=torch.bool)
        visual[0, [0, 2, 5]] = True
        embeds = torch.arange(32).reshape(1, 16, 2).float().requires_grad_()
        features = torch.arange(9).reshape(3, 3).float().requires_grad_()
        sliced = shard_decoder_inputs(
            {
                "inputs_embeds": embeds,
                "position_ids": positions,
                "attention_mask": mask,
                "visual_pos_masks": visual,
                "deepstack_visual_embeds": [features],
            },
            group,
            position_axes=3,
            clone_embeddings=True,
        )
        selected = (torch.tensor([0, 2, 5]) >= rank * local_length) & (
            torch.tensor([0, 2, 5]) < (rank + 1) * local_length
        )
        torch.testing.assert_close(sliced["inputs_embeds"], embeds[:, section])
        torch.testing.assert_close(sliced["deepstack_visual_embeds"][0], features[selected])
        (sliced["inputs_embeds"].sum() + sliced["deepstack_visual_embeds"][0].sum()).backward()
        assert features.grad is not None
        torch.testing.assert_close(features.grad, selected[:, None].float().expand_as(features))

        local_tokens = torch.tensor(float((batch["labels"] != -100).sum()))
        local_mean = torch.tensor(float(rank + 1))
        scaled = context_parallel_router_mean(local_mean, local_tokens, group)
        numerator, denominator = local_mean * local_tokens, local_tokens.clone()
        for value in (scaled, numerator, denominator):
            dist.all_reduce(value)
        torch.testing.assert_close(scaled / size, numerator / denominator)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["segmented", "chunked"])
@pytest.mark.parametrize("size", [2, 4])
def test_context_parallel_communication_objective_and_media(size: int, tmp_path: Path, backend: str) -> None:
    spawn(_check_distributed_contract, args=(size, (tmp_path / "rendezvous").as_uri(), backend), nprocs=size, join=True)
