# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU-only tests for the shared FSDP2 wrap: which mesh, in which order, with which policy.

``fully_shard`` is stubbed. What these pin is the contract every consumer (the Reasoner path and
posttrain's causal-policy models) relies on — not FSDP2's own behavior.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.parallelism.strategies.fsdp import shard_blocks_then_root


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)


class _Root(nn.Module):
    def __init__(self, n_blocks: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(2, 2)
        self.layers = nn.ModuleList([_Block() for _ in range(n_blocks)])


def _parallel_dims(*, dp_shard: int, dp_replicate: int, inference_mode: bool = False) -> MagicMock:
    """A ParallelDims stand-in with the flags and meshes ``fsdp_mesh`` reads (real accessors need a
    built mesh, which needs an initialized process group), following ``mesh.py``: in training
    ``dp_enabled`` is unconditional and ``_build_mesh`` keeps singleton axes, so the 2-D ``dp`` mesh
    and the 1-D ``dp_shard`` mesh exist at every degree, ``(1, 1)`` included; only an inference-mode
    layout without CPU offload builds no dp mesh."""
    parallel_dims = MagicMock()
    parallel_dims.dp_shard = dp_shard
    parallel_dims.dp_replicate = dp_replicate
    parallel_dims.enable_inference_mode = inference_mode
    parallel_dims.dp_shard_enabled = dp_shard > 1
    parallel_dims.dp_replicate_enabled = dp_replicate > 1
    parallel_dims.dp_enabled = dp_shard > 1 if inference_mode else True
    parallel_dims.dp_mesh = f"dp_mesh({dp_replicate},{dp_shard})" if parallel_dims.dp_enabled else None
    parallel_dims.dp_shard_mesh = f"dp_shard_mesh({dp_shard})" if parallel_dims.dp_enabled else None
    return parallel_dims


def _wrap(root: _Root, parallel_dims: MagicMock, **kwargs: object) -> list[tuple[nn.Module, dict[str, object]]]:
    calls: list[tuple[nn.Module, dict[str, object]]] = []

    def fake_fully_shard(module: nn.Module, **fsdp_kwargs: object) -> None:
        calls.append((module, fsdp_kwargs))

    with patch("cosmos_framework.parallelism.strategies.fsdp.fully_shard", fake_fully_shard):
        n = shard_blocks_then_root(
            root,
            list(reversed(list(root.layers))),
            parallel_dims,
            param_dtype=kwargs.pop("param_dtype", torch.bfloat16),  # type: ignore[arg-type]
            reduce_dtype=kwargs.pop("reduce_dtype", torch.float32),  # type: ignore[arg-type]
            **kwargs,  # type: ignore[arg-type]
        )
    assert n == len(calls)
    return calls


@pytest.mark.L0
@pytest.mark.CPU
def test_blocks_are_wrapped_in_the_given_order_and_the_root_exactly_once_last() -> None:
    root = _Root(3)
    calls = _wrap(root, _parallel_dims(dp_shard=4, dp_replicate=1))
    assert [module for module, _ in calls] == [root.layers[2], root.layers[1], root.layers[0], root]
    assert sum(module is root for module, _ in calls) == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_pure_fsdp_hands_over_the_1d_shard_mesh() -> None:
    """Without a replicate axis the 1-D mesh keeps the run off FSDP2's HSDP path (mesh.ndim decides)."""
    parallel_dims = _parallel_dims(dp_shard=4, dp_replicate=1)
    calls = _wrap(_Root(), parallel_dims)
    assert {kwargs["mesh"] for _, kwargs in calls} == {parallel_dims.dp_shard_mesh}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dp_shard", [1, 2])
def test_a_replicate_axis_hands_over_the_2d_mesh(dp_shard: int) -> None:
    """HSDP and REPLICATE-ONLY (dp_shard=1) both wrap on the 2-D mesh: replicate-only is DDP through FSDP2,
    and skipping it would leave every rank training a divergent copy with no gradient all-reduce."""
    parallel_dims = _parallel_dims(dp_shard=dp_shard, dp_replicate=4)
    calls = _wrap(_Root(), parallel_dims)
    assert calls
    assert {kwargs["mesh"] for _, kwargs in calls} == {parallel_dims.dp_mesh}


@pytest.mark.L0
@pytest.mark.CPU
def test_a_degree_one_training_layout_is_wrapped_on_its_singleton_shard_mesh() -> None:
    """Training builds a dp mesh at every degree (the wrap installs the precision policy), so (1, 1) is a
    one-rank pure-FSDP wrap on the 1-D mesh, not a skip: the helper is not a single-device guard."""
    parallel_dims = _parallel_dims(dp_shard=1, dp_replicate=1)
    calls = _wrap(_Root(), parallel_dims)
    assert calls
    assert {kwargs["mesh"] for _, kwargs in calls} == {parallel_dims.dp_shard_mesh}


@pytest.mark.L0
@pytest.mark.CPU
def test_a_layout_without_a_dp_mesh_is_refused_not_silently_skipped() -> None:
    """Only an inference-mode ParallelDims without CPU offload builds no dp mesh; handing one over is a caller
    error and must not become a wrap on nothing."""
    with pytest.raises(ValueError, match="built none"):
        _wrap(_Root(), _parallel_dims(dp_shard=1, dp_replicate=1, inference_mode=True))


@pytest.mark.L0
@pytest.mark.CPU
def test_the_root_may_not_be_listed_among_the_blocks() -> None:
    root = _Root(1)
    with (
        patch("cosmos_framework.parallelism.strategies.fsdp.fully_shard"),
        pytest.raises(ValueError, match="root module must not be listed"),
    ):
        shard_blocks_then_root(
            root,
            [root.layers[0], root],
            _parallel_dims(dp_shard=2, dp_replicate=1),
            param_dtype=None,
            reduce_dtype=None,
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_one_mixed_precision_policy_is_threaded_to_every_unit_including_no_cast() -> None:
    """``param_dtype=None`` (autocast-driven consumers) must reach FSDP2 as-is: it is the documented
    "no cast", and substituting the storage dtype would re-arm the forward-input cast."""
    calls = _wrap(_Root(2), _parallel_dims(dp_shard=2, dp_replicate=1), param_dtype=None, reduce_dtype=torch.float32)
    policies = [kwargs["mp_policy"] for _, kwargs in calls]
    assert all(policy.param_dtype is None and policy.reduce_dtype is torch.float32 for policy in policies)  # type: ignore[attr-defined]
    cast = _wrap(_Root(2), _parallel_dims(dp_shard=2, dp_replicate=1), param_dtype=torch.bfloat16, reduce_dtype=None)
    assert all(
        kwargs["mp_policy"].param_dtype is torch.bfloat16 and kwargs["mp_policy"].reduce_dtype is None  # type: ignore[attr-defined]
        for _, kwargs in cast
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_block_precision_override_preserves_side_inputs_without_changing_root_cast() -> None:
    root = _Root(2)
    calls = _wrap(
        root,
        _parallel_dims(dp_shard=2, dp_replicate=1),
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_block_forward_inputs=False,
    )
    for module, kwargs in calls:
        policy = kwargs["mp_policy"]
        assert isinstance(policy, MixedPrecisionPolicy)
        assert policy.param_dtype is torch.bfloat16 and policy.reduce_dtype is torch.float32
        assert policy.cast_forward_inputs is (module is root)


@pytest.mark.L0
@pytest.mark.CPU
def test_ignored_params_reach_only_the_root_unit() -> None:
    root = _Root(2)
    ignored = [root.embed.weight]
    calls = _wrap(root, _parallel_dims(dp_shard=2, dp_replicate=1), ignored_params=ignored)
    block_calls = [kwargs for module, kwargs in calls if module is not root]
    (root_kwargs,) = [kwargs for module, kwargs in calls if module is root]
    assert all("ignored_params" not in kwargs for kwargs in block_calls)
    assert root_kwargs["ignored_params"] == {root.embed.weight}
    # Nothing ignored: the pre-``ignored_params`` call surface is preserved exactly.
    plain = _wrap(_Root(1), _parallel_dims(dp_shard=2, dp_replicate=1))
    assert all("ignored_params" not in kwargs for _, kwargs in plain)
