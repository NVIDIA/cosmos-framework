# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU-only L0 tests for ``ParallelDims`` validation, accessors, flag logic, and ``fsdp_mesh``.

These tests cover the no-distributed-context surface — construction-time
validation, dp_shard / dp_replicate auto-inference, boolean flags, and the
pre-:meth:`build_meshes` accessor contract.  Tests that need a real
``DeviceMesh`` (mesh shapes, rank/size helpers) live in the multi-rank
suites under ``projects/cosmos3/cosmos3/models/mot/``.

pytest projects/cosmos3/cosmos3/utils/parallelism_test.py -v
"""

from unittest.mock import MagicMock

import pytest

from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh

# --- dp_shard / dp_replicate auto-inference ---------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_shard_auto_inferred_to_world_size():
    """Overlay semantics: dp_shard auto-infers to world_size when -1, ignoring cp/cfgp."""
    pd = ParallelDims(world_size=8, dp_shard=-1, dp_replicate=1)
    assert pd.dp_shard == 8


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_shard_auto_with_cp_overlay():
    """cp is an overlay axis, so it does NOT reduce auto-inferred dp_shard."""
    pd = ParallelDims(world_size=8, dp_shard=-1, dp_replicate=1, cp=2)
    assert pd.dp_shard == 8
    assert pd.cp == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_shard_zero_treated_as_auto_infer():
    """dp_shard <= 0 (not just -1) hits the auto-infer branch."""
    pd = ParallelDims(world_size=4, dp_shard=0, dp_replicate=1)
    assert pd.dp_shard == 4


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_shard_clamped_when_larger_than_world_size():
    """dp_shard > world_size clamps down + warns rather than failing fast."""
    pd = ParallelDims(world_size=4, dp_shard=8, dp_replicate=-1)
    assert pd.dp_shard == 4
    assert pd.dp_replicate == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_replicate_auto_inferred_from_dp_shard():
    """dp_replicate auto-infers to world_size // dp_shard when -1."""
    pd = ParallelDims(world_size=16, dp_shard=8, dp_replicate=-1)
    assert pd.dp_replicate == 2


# Note: VLM-specific cp/cfgp gating now lives inline in
# projects/cosmos3/cosmos3/models/vlm_model.py::_init_vlm — ParallelDims itself
# accepts both axes for VFM use.


# --- boolean flags ----------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_shard_enabled_property():
    pd = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1)
    assert pd.dp_shard_enabled
    assert not pd.dp_replicate_enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_replicate_enabled_property():
    pd = ParallelDims(world_size=8, dp_shard=4, dp_replicate=2)
    assert pd.dp_shard_enabled
    assert pd.dp_replicate_enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_cp_enabled_property():
    pd = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cp=2)
    assert pd.cp_enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_cfgp_enabled_property():
    pd = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cfgp=2, enable_inference_mode=True)
    assert pd.cfgp_enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_lb_enabled_property():
    pd = ParallelDims(world_size=8, dp_shard=8, dp_replicate=1, lb=4)
    assert pd.lb_enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_lb_disabled_by_default():
    """Same default-1-disables convention as cp/cfgp."""
    pd = ParallelDims(world_size=8, dp_shard=8, dp_replicate=1)
    assert not pd.lb_enabled
    assert pd.lb_size == 1
    assert pd.lb_rank == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_enabled_training_vs_inference():
    """``dp_enabled`` ignores dp_replicate when ``enable_inference_mode`` is True."""
    train = ParallelDims(world_size=4, dp_shard=1, dp_replicate=-1)
    assert train.dp_replicate == 4
    assert train.dp_enabled  # dp_replicate>1 counts in training mode

    infer = ParallelDims(world_size=4, dp_shard=1, dp_replicate=4, enable_inference_mode=True)
    assert not infer.dp_enabled  # dp_replicate ignored; dp_shard==1 → off

    infer_with_shard = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, enable_inference_mode=True)
    assert infer_with_shard.dp_enabled

    hsdp = ParallelDims(world_size=8, dp_shard=4, dp_replicate=2)
    assert hsdp.dp_enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_replicate_only_has_no_shard_axis():
    """DDP-style replicate-only configs must not trigger FSDP2 wrapping."""
    pd = ParallelDims(world_size=4, dp_shard=1, dp_replicate=-1)
    assert pd.dp_replicate == 4
    assert pd.dp_enabled
    assert pd.dp_replicate_enabled
    assert not pd.dp_shard_enabled


# --- partition validation ---------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_raises_on_dp_partition_mismatch():
    """dp_replicate * dp_shard must equal world_size."""
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        ParallelDims(world_size=4, dp_shard=2, dp_replicate=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_raises_on_cp_partition_mismatch():
    """cfgp * cp must divide world_size for the overlay grid to be well-formed."""
    # world=6 with cfgp=1, cp=4 → 4 doesn't divide 6 → must raise.
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        ParallelDims(world_size=6, dp_shard=6, dp_replicate=1, cp=4)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_cfgp_outside_inference():
    with pytest.raises(ValueError, match="enable_inference_mode is False"):
        ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cfgp=2)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_cfgp_invalid_value():
    """cfgp must be 1 or 2 — anything else raises immediately."""
    with pytest.raises(ValueError, match="CFG Parallelism"):
        ParallelDims(world_size=8, dp_shard=8, dp_replicate=1, cfgp=3, enable_inference_mode=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_accepts_cp_above_32() -> None:
    """CP has no fixed upper bound; attention validates the model's query-head limit."""
    pd = ParallelDims(world_size=128, dp_shard=128, cp=64)
    assert pd.cp == 64


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_cp_larger_than_world_size() -> None:
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        ParallelDims(world_size=32, dp_shard=32, cp=64)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_cp_zero():
    with pytest.raises(ValueError, match="Context Parallelism"):
        ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cp=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_lb_not_dividing_world_size():
    """world=8 with lb=3 → 3 does not divide 8 → must raise, same shape as the cp check."""
    with pytest.raises(ValueError, match="lb"):
        ParallelDims(world_size=8, dp_shard=8, dp_replicate=1, lb=3)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_lb_out_of_range():
    with pytest.raises(ValueError, match="VAE load-balance"):
        ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, lb=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_rejects_lb_larger_than_world_size():
    with pytest.raises(ValueError, match="VAE load-balance"):
        ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, lb=8)


@pytest.mark.L0
@pytest.mark.CPU
def test_lb_independent_of_cp_and_cfgp():
    """lb has no divisibility relationship to cp/cfgp -- it is its own overlay axis."""
    pd = ParallelDims(world_size=16, dp_shard=16, dp_replicate=1, cp=2, lb=8, enable_inference_mode=False)
    assert pd.lb_enabled
    assert pd.cp_enabled


# --- HSDP -------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_hsdp_dp_replicate_preserved():
    """ParallelDims preserves explicitly-set dp_replicate=2 for HSDP configs."""
    pd = ParallelDims(world_size=16, dp_shard=8, dp_replicate=2, cp=1)
    assert pd.dp_replicate == 2
    assert pd.dp_shard == 8


# --- mesh accessors (pre-build_meshes contract) -----------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_mesh_dict_starts_empty():
    """Until ``build_meshes()`` is called, ``mesh`` is an empty dict (not None)."""
    pd = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1)
    assert isinstance(pd.mesh, dict)
    assert pd.mesh == {}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "accessor",
    ["dp_mesh", "dp_shard_mesh", "dp_replicate_mesh", "cp_mesh", "cfgp_mesh", "lb_mesh"],
)
def test_mesh_accessor_returns_none_before_build(accessor):
    """All named mesh accessors return None before ``build_meshes()`` runs."""
    pd = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cp=1, cfgp=1, lb=1)
    assert getattr(pd, accessor) is None


# --- fsdp_mesh selection ----------------------------------------------------
#
# These assert only which accessor fsdp_mesh reaches for, since real meshes need a
# distributed context; the resulting mesh SHAPES are covered by the multi-rank suites
# under projects/cosmos3/cosmos3/models/mot/.


@pytest.fixture
def sentinel_meshes(monkeypatch):
    """Stub the two dp mesh accessors so selection is observable without distributed."""
    dp, dp_shard = object(), object()
    monkeypatch.setattr(ParallelDims, "dp_mesh", property(lambda self: dp))
    monkeypatch.setattr(ParallelDims, "dp_shard_mesh", property(lambda self: dp_shard))
    return dp, dp_shard


@pytest.mark.L0
@pytest.mark.CPU
def test_fsdp_mesh_uses_1d_shard_mesh_for_pure_fsdp(sentinel_meshes):
    """dp_replicate == 1 must yield the 1-D shard mesh, NOT the 2-D (1, N) dp_mesh.

    Handing over a 2-D mesh here would put a pure-FSDP run on FSDP2's HSDP path, whose
    extra all_reduce over a one-rank replicate group is a correctness no-op and so would
    not be caught by any loss- or gradient-comparing test.
    """
    dp, dp_shard = sentinel_meshes
    pd = ParallelDims(world_size=8, dp_shard=8, dp_replicate=1)
    assert fsdp_mesh(pd) is dp_shard
    assert fsdp_mesh(pd) is not dp


@pytest.mark.L0
@pytest.mark.CPU
def test_fsdp_mesh_uses_1d_shard_mesh_when_dp_replicate_auto_infers_to_one(sentinel_meshes):
    """The default dp_shard=-1 config auto-infers dp_replicate=1, so it is the common case."""
    _, dp_shard = sentinel_meshes
    pd = ParallelDims(world_size=8, dp_shard=-1, dp_replicate=-1)
    assert pd.dp_replicate == 1
    assert fsdp_mesh(pd) is dp_shard


@pytest.mark.L0
@pytest.mark.CPU
def test_fsdp_mesh_uses_2d_mesh_for_hsdp(sentinel_meshes):
    """A real replicate axis needs the 2-D mesh so FSDP2 takes the HSDP path."""
    dp, _ = sentinel_meshes
    pd = ParallelDims(world_size=16, dp_shard=8, dp_replicate=2)
    assert fsdp_mesh(pd) is dp


@pytest.mark.L0
@pytest.mark.CPU
def test_fsdp_mesh_uses_2d_mesh_for_replicate_only(sentinel_meshes):
    """Replicate-only (dp_shard == 1) keeps the 2-D mesh; dp_shard_mesh would be degenerate."""
    dp, _ = sentinel_meshes
    pd = ParallelDims(world_size=4, dp_shard=1, dp_replicate=4)
    assert fsdp_mesh(pd) is dp


@pytest.mark.L0
@pytest.mark.CPU
def test_fsdp_mesh_uses_1d_mesh_for_single_rank_cpu_offload(sentinel_meshes):
    """Singleton offload must stay on FSDP2's 1-D FSDP path."""
    dp, dp_shard = sentinel_meshes
    pd = ParallelDims(
        world_size=1,
        dp_shard=1,
        dp_replicate=1,
        enable_inference_mode=True,
        fsdp_cpu_offload=True,
    )
    assert pd.dp_enabled
    assert fsdp_mesh(pd) is dp_shard
    assert fsdp_mesh(pd) is not dp


@pytest.mark.L0
@pytest.mark.CPU
def test_fsdp_cpu_offload_rejects_training_mode() -> None:
    with pytest.raises(ValueError, match="only in inference mode"):
        ParallelDims(world_size=1, dp_shard=1, dp_replicate=1, fsdp_cpu_offload=True)


# --- expert parallelism -----------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_ep_disabled_by_default() -> None:
    """ep defaults to 1, and dp_shard_with_ep is left untouched when EP is off."""
    pd = ParallelDims(world_size=8, dp_shard=8, dp_replicate=1)
    assert pd.ep == 1
    assert not pd.ep_enabled
    assert pd.dp_shard_with_ep == -1


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dp_shard_with_ep", [-1, 2], ids=["inferred", "explicit"])
def test_dp_shard_with_ep_is_independent_of_dense_sharding(dp_shard_with_ep: int) -> None:
    """Expert sharding can be explicit or auto-inferred as world_size // ep."""
    pd = ParallelDims(world_size=8, dp_shard=8, dp_replicate=1, ep=4, dp_shard_with_ep=dp_shard_with_ep)
    assert pd.ep_enabled
    assert pd.dp_shard_with_ep == 2
    # The non-MoE partition is unaffected by EP.
    assert pd.dp_shard == 8
    assert pd.dp_replicate == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_raises_on_ep_partition_mismatch() -> None:
    """dp_shard_with_ep * ep must equal world_size."""
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        ParallelDims(world_size=8, dp_shard=8, dp_replicate=1, dp_shard_with_ep=2, ep=2)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("dp_shard_with_ep", "dp_replicate_with_ep", "expected"),
    [(-1, 1, (4, 1)), (-1, 2, (2, 2)), (1, 4, (1, 4))],
    ids=["default", "shard-inferred", "explicit"],
)
def test_expert_replicate_and_shard_degrees(
    dp_shard_with_ep: int, dp_replicate_with_ep: int, expected: tuple[int, int]
) -> None:
    """The expert shard degree infers from the replicate degree, which defaults to FSDP-only (1)."""
    pd = ParallelDims(world_size=16, ep=4, dp_shard_with_ep=dp_shard_with_ep, dp_replicate_with_ep=dp_replicate_with_ep)
    assert (pd.dp_shard_with_ep, pd.dp_replicate_with_ep) == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_raises_on_expert_replicate_partition_mismatch() -> None:
    """dp_replicate_with_ep * dp_shard_with_ep * ep must equal world_size; the error names the config keys to set."""
    with pytest.raises(ValueError, match="dp_replicate_with_ep.*Set expert_data_parallel_replicate_degree"):
        ParallelDims(world_size=8, ep=2, dp_shard_with_ep=2, dp_replicate_with_ep=3)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("dp_replicate_with_ep", "expected"),
    [(1, ([4, 2], ["dp_shard", "ep"])), (2, ([2, 2, 2], ["dp_replicate", "dp_shard", "ep"]))],
    ids=["no-replicate", "replicate"],
)
def test_moe_mesh_adds_replicate_axis_only_when_replicated(
    monkeypatch: pytest.MonkeyPatch, dp_replicate_with_ep: int, expected: tuple[list[int], list[str]]
) -> None:
    """A singleton expert replicate axis is left out, so existing runs keep the 2-D (dp_shard, ep) mesh."""
    pd = ParallelDims(world_size=8, ep=2, dp_replicate_with_ep=dp_replicate_with_ep)
    built: dict[tuple[str, ...], list[int]] = {}

    def record(device_type: str, dims: list[int], names: list[str]) -> object:
        built[tuple(names)] = dims
        return MagicMock()

    monkeypatch.setattr(pd, "_build_mesh", record)
    pd.build_meshes(device_type="cpu")
    dims, names = expected
    assert built[tuple(names)] == dims


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ep", [0, -1])
def test_invalid_ep_degree_rejected(ep: int) -> None:
    with pytest.raises(ValueError, match="EP .*must be >= 1"):
        ParallelDims(world_size=8, ep=ep)


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_ep_rejects_groups_spanning_cfg_branches() -> None:
    # EP groups are contiguous ranks and CP is the innermost overlay axis: with CP1 x CFG2 an EP2 group would
    # hold one rank of each CFG branch.
    with pytest.raises(ValueError, match="EP must divide CP"):
        ParallelDims(world_size=2, cp=1, cfgp=2, ep=2, enable_inference_mode=True)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("dp_shard", "fsdp_cpu_offload"), [(2, False), (-1, False), (1, True)], ids=["fsdp", "auto-fsdp", "offload"]
)
def test_inference_ep_rejects_expert_fsdp_across_replicas(dp_shard: int, fsdp_cpu_offload: bool) -> None:
    with pytest.raises(ValueError, match="EP with FSDP requires a single inference replica"):
        ParallelDims(
            world_size=8,
            dp_shard=dp_shard,
            cp=2,
            ep=2,
            enable_inference_mode=True,
            fsdp_cpu_offload=fsdp_cpu_offload,
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("inference", "ep", "dp_shard", "cp"),
    [(False, 2, 2, 2), (True, 1, 2, 2), (True, 2, 1, 2), (True, 2, 2, 8)],
    ids=["training", "no-ep", "no-fsdp", "one-replica"],
)
def test_ep_replica_guard_preserves_supported_layouts(inference: bool, ep: int, dp_shard: int, cp: int) -> None:
    dims = ParallelDims(world_size=8, dp_shard=dp_shard, cp=cp, ep=ep, enable_inference_mode=inference)
    assert dims.ep == ep and dims.dp_shard == dp_shard and dims.cp == cp
