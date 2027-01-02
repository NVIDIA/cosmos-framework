# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU-only tests for which data-parallel shapes ``parallelize_vlm.apply_fsdp`` wraps.

``fully_shard`` is stubbed: what these pin is the decision to wrap and the mesh handed
over, which is where a replicate-only run silently loses its gradient synchronization —
not FSDP2's own behavior.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.reasoner.parallelize import apply_ep, apply_fsdp, parallelize


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)


class _Root(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block()])


def _hf_model() -> MagicMock:
    """An HFModel stand-in: only ``.model`` and ``.sound_und`` are read here."""
    model = MagicMock()
    model.model = _Root()
    model.sound_und = False
    return model


def _parallel_dims(*, dp_shard: int, dp_replicate: int) -> MagicMock:
    """A ParallelDims stand-in with the flags and meshes ``apply_fsdp`` reads.

    Mocked rather than real because the real accessors return meshes only after
    ``build_meshes``, which needs an initialized process group.
    """
    parallel_dims = MagicMock()
    parallel_dims.dp_shard = dp_shard
    parallel_dims.dp_replicate = dp_replicate
    parallel_dims.dp_shard_enabled = dp_shard > 1
    parallel_dims.dp_replicate_enabled = dp_replicate > 1
    parallel_dims.dp_enabled = dp_shard > 1 or dp_replicate > 1
    parallel_dims.dp_mesh = "dp_mesh(dp_replicate,dp_shard)"
    parallel_dims.dp_shard_mesh = "dp_shard_mesh" if dp_shard > 1 else None
    return parallel_dims


def _wrapped_with(parallel_dims: MagicMock) -> list[tuple[nn.Module, object]]:
    """Run ``apply_fsdp`` with ``fully_shard`` stubbed; return (module, mesh) per call."""
    model = _hf_model()
    slots = [(model.model, "layers", block) for block in model.model.layers]
    calls: list[tuple[nn.Module, object]] = []

    def fake_fully_shard(module: nn.Module, **kwargs: object) -> None:
        calls.append((module, kwargs["mesh"]))

    # The wrap runs in the shared strategy module; the reasoner module keeps its own ``fully_shard``
    # only for the Qwen3.5 fp32-decay units, which this stand-in does not have.
    with (
        patch("cosmos_framework.parallelism.strategies.fsdp.fully_shard", fake_fully_shard),
        patch("cosmos_framework.model.reasoner.parallelize.fully_shard", fake_fully_shard),
    ):
        apply_fsdp(model, slots, parallel_dims, ParallelismConfig(), "bfloat16")
    return calls




@pytest.mark.L0
@pytest.mark.CPU
def test_apply_fsdp_wraps_a_replicate_only_run() -> None:
    """dp_shard=1, dp_replicate=world_size must still be wrapped.

    Nothing else in this path synchronizes gradients — there is no DDP wrapper — so
    skipping here would let every rank train its own divergent copy of the model and
    report a plausible-looking loss. FSDP2 reads the 2-D mesh as HSDP, and a shard dim of
    size 1 leaves each rank with whole parameters and an all-reduce over the replicate dim.
    """
    parallel_dims = _parallel_dims(dp_shard=1, dp_replicate=8)

    calls = _wrapped_with(parallel_dims)

    assert calls, "replicate-only must not be skipped"
    # The 2-D mesh, not the 1-D shard sub-mesh: fully_shard picks HSDP from mesh.ndim
    # alone, and dp_shard_mesh does not even exist without a shard axis.
    assert {mesh for _, mesh in calls} == {parallel_dims.dp_mesh}


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_fsdp_skips_a_single_process_run() -> None:
    """No data-parallel axis at all means nothing to shard and nothing to reduce."""
    assert _wrapped_with(_parallel_dims(dp_shard=1, dp_replicate=1)) == []


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_fsdp_keeps_the_1d_mesh_for_pure_fsdp() -> None:
    """Unchanged path: without a replicate axis the 1-D shard mesh is handed over, which
    keeps a pure-FSDP run off the HSDP path and its one-rank all_reduce per step."""
    parallel_dims = _parallel_dims(dp_shard=8, dp_replicate=1)

    calls = _wrapped_with(parallel_dims)

    assert calls
    assert {mesh for _, mesh in calls} == {parallel_dims.dp_shard_mesh}


class _Tower(nn.Module):
    """A vision tower or sound encoder stand-in: repeated blocks plus a head outside them."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.head = nn.Linear(2, 2)


class _SoundModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Tower()
        self.projector = nn.Linear(2, 2)


class _VLM(nn.Module):
    """An HF ``*ForConditionalGeneration`` stand-in: ``model.visual``, decoder layers and a sound model."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = _Tower()
        self.model.layers = nn.ModuleList([_Block(), _Block()])
        self.sound_und_model = _SoundModel()


def _vlm_hf_model(*, model_type: str = "qwen3_vl") -> MagicMock:
    model = MagicMock()
    model.model = _VLM()
    model.sound_und = True
    model.hf_config.model_type = model_type
    return model


def _wrap_vlm(model: MagicMock, config: ParallelismConfig) -> list[tuple[nn.Module, dict[str, object]]]:
    """Run ``apply_fsdp`` on an HSDP layout with ``fully_shard`` stubbed; return (module, kwargs) per call."""
    inner = model.model
    towers = (inner.model.visual, inner.sound_und_model.encoder)
    slots = [(inner.model, "layers", block) for block in inner.model.layers]
    slots += [(tower.blocks, str(index), block) for tower in towers for index, block in enumerate(tower.blocks)]
    calls: list[tuple[nn.Module, dict[str, object]]] = []

    def fake_fully_shard(module: nn.Module, **kwargs: object) -> None:
        calls.append((module, kwargs))

    with (
        patch("cosmos_framework.parallelism.strategies.fsdp.fully_shard", fake_fully_shard),
        patch("cosmos_framework.model.reasoner.parallelize.fully_shard", fake_fully_shard),
    ):
        apply_fsdp(model, slots, _parallel_dims(dp_shard=2, dp_replicate=2), config, "bfloat16")
    return calls


@pytest.mark.L0
@pytest.mark.CPU
def test_whole_encoders_become_one_unit_each_on_the_dp_mesh() -> None:
    """The vision tower and sound encoder are wrapped first, whole, on the same HSDP mesh and precision as every
    other unit; their blocks are not wrapped again, and the sound projector stays in the root unit."""
    model = _vlm_hf_model()
    inner = model.model
    calls = _wrap_vlm(model, ParallelismConfig(fsdp_whole_encoders=True))

    assert [module for module, _ in calls] == [
        inner.model.visual,
        inner.sound_und_model.encoder,
        *reversed(inner.model.layers),
        inner,
    ]
    assert {kwargs["mesh"] for _, kwargs in calls} == {"dp_mesh(dp_replicate,dp_shard)"}
    for _, kwargs in calls:
        assert "reshard_after_forward" not in kwargs
        assert kwargs["mp_policy"].param_dtype == torch.bfloat16
        assert kwargs["mp_policy"].reduce_dtype == torch.float32  # fsdp_master_dtype, as for every other unit


@pytest.mark.L0
@pytest.mark.CPU
def test_whole_encoders_leave_a_frozen_sound_encoder_outside_fsdp() -> None:
    """A frozen sound encoder is not a unit: its parameters stay ignored by the root as before."""
    model = _vlm_hf_model()
    inner = model.model
    frozen = set(inner.sound_und_model.encoder.parameters())
    for parameter in frozen:
        parameter.requires_grad_(False)

    calls = _wrap_vlm(model, ParallelismConfig(fsdp_whole_encoders=True))

    wrapped = [module for module, _ in calls]
    assert wrapped[0] is inner.model.visual
    assert inner.sound_und_model.encoder not in wrapped
    root_module, root_kwargs = calls[-1]
    assert root_module is inner
    assert root_kwargs["ignored_params"] == frozen


@pytest.mark.L0
@pytest.mark.CPU
def test_encoders_stay_sharded_per_layer_by_default() -> None:
    """Without the flag nothing changes: every block, tower blocks included, is its own unit on the HSDP mesh."""
    model = _vlm_hf_model()
    calls = _wrap_vlm(model, ParallelismConfig())

    assert {kwargs["mesh"] for _, kwargs in calls} == {"dp_mesh(dp_replicate,dp_shard)"}
    assert len(calls) == 2 + 2 + 2 + 1  # decoder layers, vision blocks, sound blocks, root
    assert all("reshard_after_forward" not in kwargs for _, kwargs in calls)


@pytest.mark.L0
@pytest.mark.CPU
def test_whole_encoders_refuse_qwen35() -> None:
    """Qwen3.5 calls its vision tower a variable number of times per step; a separate unit would desynchronize."""
    with pytest.raises(ValueError, match="Qwen3.5"):
        _wrap_vlm(_vlm_hf_model(model_type="qwen3_5"), ParallelismConfig(fsdp_whole_encoders=True))


class _EveryExpertBlock(nn.Module):
    """A MoE block, as expert parallelism finds them, whose tokens go to all of its experts."""

    _ep_compiled_regions = ("_route_fn",)

    def __init__(self, num_experts: int) -> None:
        super().__init__()
        self.experts = nn.Module()
        self.experts.top_k = num_experts
        self.experts.gate_up_proj = nn.Parameter(torch.zeros(num_experts, 4, 2))  # [E,2I,D]


@pytest.mark.L0
@pytest.mark.CPU
def test_compiled_expert_parallelism_refuses_selective_checkpointing() -> None:
    """Compiled EP regions inside a selective checkpoint corrupt the saved attention outputs; refused at setup."""
    with patch("cosmos_framework.model.reasoner.parallelize.apply_ep") as ep:
        with pytest.raises(ValueError, match="does not support selective activation checkpointing"):
            parallelize(
                MagicMock(),
                MagicMock(ep_enabled=True),
                ParallelismConfig(),
                "bfloat16",
                ActivationCheckpointingConfig(mode="selective"),
                CompileConfig(enabled=True),
            )
    ep.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_expert_parallelism_refuses_routing_every_token_to_every_expert() -> None:
    """No recipe routes every token to every expert, and the compiled routing region cannot compile that top-k."""
    with pytest.raises(ValueError, match="fewer experts than there are"):
        apply_ep(MagicMock(model=nn.Sequential(_EveryExpertBlock(4))), MagicMock(), ParallelismConfig())
