# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Request-local text K/V reuse inside ``MoTPipelineExecutor.generate_latents`` on CPU (RF-033-2 B).

The regression tests' recording denoiser gains the decoder stack the installer rewires
(``language_model.model.layers``), so the route's real branch runs here: eligibility, the request-scoped dispatch
install, one memory stack per guidance branch with its fill-then-gen-only sequence, and nothing of it for ineligible
requests. One two-rank gloo session pins the production collective sequence of the sampling alignment
(``sampling_batches.SamplingAlignment``) on the shard group and on the CFG-parallel pair: the int32 MIN of the request
agreement and the uint8 MIN of text K/V eligibility after the seed broadcast, one int32 all-gather per solver call, and the
final all-gather in which every rank reports its solver done. A four-rank session on a training mesh whose EP group spans
two shard groups pins the same sequence over every rank.
"""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.model.mot.attention.mot_attention import dispatch_attention
from cosmos_framework.model.mot.inference_text_kv_memory import InferenceTextKVMemoryState
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot import text_kv_reuse
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    COMMON,
    REFERENCE_ATOL,
    REFERENCE_T2I_LATENT,
    T2I_REQUEST,
    _Denoiser,
    _snapshot,
    _TextTokenizer,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

LAYERS = 2
STEPS = COMMON["num_steps"]


class _Attention:
    def __init__(self) -> None:
        self.dispatch_attention_fn = dispatch_attention


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _StackedDenoiser(_Denoiser):
    """The regression denoiser plus a decoder stack and a record of the memory each forward receives.

    Each forward records whether a memory arrived, what ``is_gen_only()`` read before the forward, which cache stack
    it wraps and which dispatcher layer 0 carried; it then plays the decoder's part (``unified_mot.py:1580-1604``):
    one und K/V write per layer, so the next forward over the same stack reads gen-only.
    """

    def __init__(self, fail_at: int | None = None) -> None:
        super().__init__()
        self.language_model = SimpleNamespace(model=SimpleNamespace(layers=[_Layer() for _ in range(LAYERS)]))
        self.memories: list[dict[str, Any]] = []
        self.fail_at = fail_at

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        correct_cp_gradients: bool = False,
        bounded_cp_output_gather: bool = False,
    ) -> dict[str, Any]:
        assert packed_seq.vision is not None
        record: dict[str, Any] = {
            "present": memory is not None,
            "gen_only": None,
            "stack": None,
            "dispatch": self.language_model.model.layers[0].self_attn.dispatch_attention_fn.__name__,
            "items": len(packed_seq.vision.tokens),
        }
        if memory is not None:
            assert isinstance(memory, InferenceTextKVMemoryState)
            record["gen_only"] = memory.is_gen_only()
            record["stack"] = id(memory._text_kv_cache)
            und = torch.zeros(1, 1, 1, 1)
            for index in range(LAYERS):
                memory.write_for_layer(index, (und, und, und, und))
        self.memories.append(record)
        if self.fail_at is not None and len(self.calls) + 1 == self.fail_at:
            raise RuntimeError("injected")
        return super().forward(packed_seq, memory=memory, video_temporal_causal=video_temporal_causal)


def _dispatchers(net: torch.nn.Module) -> list[Any]:
    return [layer.self_attn.dispatch_attention_fn for layer in net.language_model.model.layers]


def _build(path: Path, net: torch.nn.Module | None = None) -> MoTPipelineExecutor:
    return build_mot_inference_executor(net or _StackedDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))


def _run(executor: MoTPipelineExecutor, request: dict[str, Any] = T2I_REQUEST, **overrides: Any) -> list[torch.Tensor]:
    options = dict(COMMON) | dict(request) | overrides
    prompts = options.pop("prompts")
    return executor.generate_latents(prompts, **options)


def _by_stack(net: _StackedDenoiser) -> dict[int, list[bool]]:
    """The ``is_gen_only()`` sequence each cache stack produced, in order of first use."""
    sequences: dict[int, list[bool]] = {}
    for record in net.memories:
        assert record["present"], record
        sequences.setdefault(record["stack"], []).append(record["gen_only"])
    return sequences


def _schedule(path: Path) -> list[float]:
    """The solver's timesteps for the common request (descending), from an unguided probe run."""
    probe = _build(path / "probe")
    _run(probe, guidance=1.0)
    return [timestep for _, timestep in probe.pipeline.net.calls]


# ---- single process -------------------------------------------------------------------------------------------


def test_guided_request_fills_then_runs_gen_only_per_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(text_kv_reuse, "_UNBOUND_WARNED", False)
    monkeypatch.setattr(text_kv_reuse, "log", SimpleNamespace(warning=lambda message: pytest.fail(message)))
    executor = _build(tmp_path)
    net = executor.pipeline.net
    (latent,) = _run(executor)
    assert len(net.calls) == 2 * STEPS
    # The real-shaped network never takes the declared D-B1 branch.
    assert text_kv_reuse._UNBOUND_WARNED is False
    assert all(record["dispatch"] == "dispatch_attention_with_text_kv_memory" for record in net.memories)
    assert all(fn is dispatch_attention for fn in _dispatchers(net))
    sequences = _by_stack(net)
    assert list(sequences.values()) == [[False] + [True] * (STEPS - 1)] * 2  # the conditional, then the unconditional
    assert [record["stack"] for record in net.memories] == [*sequences] * STEPS  # cond, uncond per step
    # The memory plumbing leaves the solver's arithmetic alone: the regression latent of the same request.
    torch.testing.assert_close(latent.flatten(), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL)


def test_unguided_request_uses_the_conditional_stack_only(tmp_path: Path) -> None:
    executor = _build(tmp_path)
    net = executor.pipeline.net
    _run(executor, guidance=1.0)
    assert len(net.calls) == STEPS
    assert list(_by_stack(net).values()) == [[False] + [True] * (STEPS - 1)]
    assert all(fn is dispatch_attention for fn in _dispatchers(net))


def test_interval_steps_use_the_conditional_stack_and_guided_steps_the_pair(tmp_path: Path) -> None:
    timesteps = _schedule(tmp_path)
    executor = _build(tmp_path)
    net = executor.pipeline.net
    _run(executor, guidance_interval=(timesteps[3], timesteps[0]))  # the two middle steps are guided
    assert [record["items"] for record in net.memories] == [1] * 6
    stacks = _by_stack(net)
    conditional, unconditional = stacks.values()
    assert conditional == [False, True, True, True] and unconditional == [False, True]


def test_batched_cfg_shares_one_stack_for_the_fused_forward(tmp_path: Path) -> None:
    timesteps = _schedule(tmp_path)
    executor = _build(tmp_path)
    net = executor.pipeline.net
    _run(executor, use_batched_cfg=True, guidance_interval=(timesteps[3], timesteps[0]))
    assert [record["items"] for record in net.memories] == [1, 2, 2, 1]
    conditional, batched = _by_stack(net).values()
    assert conditional == [False, True] and batched == [False, True]
    fused = _build(tmp_path / "fused")
    _run(fused, use_batched_cfg=True)
    assert [record["items"] for record in fused.pipeline.net.memories] == [2] * STEPS
    assert list(_by_stack(fused.pipeline.net).values()) == [[False] + [True] * (STEPS - 1)]


@pytest.mark.parametrize("case", ["editing_source", "two_prompts"])
def test_ineligible_requests_receive_no_memory_and_keep_the_dispatch(tmp_path: Path, case: str) -> None:
    executor = _build(tmp_path)
    net = executor.pipeline.net
    if case == "editing_source":
        _run(executor, editing_sources=[torch.zeros(3, 1, COMMON["height"], COMMON["width"])])
    else:
        _run(executor, dict(prompts=["a cat", "a dog running"], seed=[7, 11], num_frames=1))
    assert net.memories and all(not record["present"] for record in net.memories)
    assert all(record["dispatch"] == "dispatch_attention" for record in net.memories)
    assert all(fn is dispatch_attention for fn in _dispatchers(net))


def test_dispatch_is_restored_when_the_solver_raises(tmp_path: Path) -> None:
    executor = _build(tmp_path, _StackedDenoiser(fail_at=3))
    net = executor.pipeline.net
    with pytest.raises(RuntimeError, match="injected"):
        _run(executor)
    assert len(net.calls) == 2
    assert net.memories[-1]["dispatch"] == "dispatch_attention_with_text_kv_memory"
    assert all(fn is dispatch_attention for fn in _dispatchers(net))


def test_supplied_network_without_a_decoder_stack_warns_once_and_stays_uncached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-B1 on the route: a bare denoiser (the regression tests' double) samples as before, with one warning."""
    warnings: list[str] = []
    monkeypatch.setattr(text_kv_reuse, "_UNBOUND_WARNED", False)
    monkeypatch.setattr(text_kv_reuse, "log", SimpleNamespace(warning=warnings.append))
    executor = _build(tmp_path, _Denoiser())
    (latent,) = _run(executor)
    _run(executor)
    assert len(executor.pipeline.net.calls) == 4 * STEPS
    assert len(warnings) == 1 and "_Denoiser" in warnings[0]
    torch.testing.assert_close(latent.flatten(), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL)


# ---- two ranks: the collective sequence -----------------------------------------------------------------------
#
# One spawned gloo session runs three scenarios with the real-shaped network: ``dp_shard2`` (both ranks the same
# eligible request), ``dp_shard2_mixed`` (rank 1 holds a two-prompt batch, ineligible, so the MIN turns both off) and
# ``cfgp2`` (the pair splits the branches). Every ``all_reduce`` and ``all_gather`` is recorded.

_TWO_PROMPTS: dict[str, Any] = dict(prompts=["a cat", "a dog running"], seed=[7, 11], num_frames=1)
# Each scenario: its ParallelDims keywords and one request per rank.
_INFERENCE_2: dict[str, Any] = dict(world_size=2, cp=1, enable_inference_mode=True)
_SCENARIOS: dict[str, dict[str, Any]] = {
    "dp_shard2": {
        "dims": dict(_INFERENCE_2, dp_shard=2, dp_replicate=1, cfgp=1),
        "requests": [T2I_REQUEST, T2I_REQUEST],
    },
    "dp_shard2_mixed": {
        "dims": dict(_INFERENCE_2, dp_shard=2, dp_replicate=1, cfgp=1),
        "requests": [T2I_REQUEST, _TWO_PROMPTS],
    },
    "cfgp2": {"dims": dict(_INFERENCE_2, dp_shard=1, dp_replicate=2, cfgp=2), "requests": [T2I_REQUEST, T2I_REQUEST]},
}
# Online sampling on a training mesh whose EP group spans both dense shard groups: shard groups [0, 1] and [2, 3],
# EP group [0, 1, 2, 3]. ``ep4_mixed`` gives the second shard group two-prompt (ineligible) requests, so only the
# agreement over every rank tells the first one that its EP peers will run the understanding tower.
_TRAINING_EP4: dict[str, Any] = dict(world_size=4, dp_shard=2, dp_replicate=2, cp=1, cfgp=1, ep=4)
_EP_SCENARIOS: dict[str, dict[str, Any]] = {
    "ep4": {"dims": _TRAINING_EP4, "requests": [T2I_REQUEST] * 4},
    "ep4_mixed": {"dims": _TRAINING_EP4, "requests": [T2I_REQUEST, T2I_REQUEST, _TWO_PROMPTS, _TWO_PROMPTS]},
}


def _worker(rank: int, directory: str, world_size: int, scenarios: dict[str, dict[str, Any]]) -> None:
    root = Path(directory)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'gloo-init'}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=15),
    )
    report: dict[str, Any] = {"rank": rank, "scenarios": {}}
    real_all_reduce = torch.distributed.all_reduce
    real_all_gather = torch.distributed.all_gather
    try:
        for name, scenario in scenarios.items():
            item: dict[str, Any] = {}
            report["scenarios"][name] = item
            try:
                request = scenario["requests"][rank]
                reference = _build(root / f"reference-{name}-{rank}")  # single process, no mesh
                expected = _run(reference, request)
                net = _StackedDenoiser()
                net.parallel_dims = dims = ParallelDims(**scenario["dims"])
                dims.build_meshes(device_type="cpu")
                executor = _build(root / f"{name}-{rank}", net)
                reductions: list[dict[str, Any]] = []

                def group_label(group: Any) -> str:
                    if dims.dp_shard_enabled and group is dims.dp_shard_mesh.get_group():
                        return "dp_shard"
                    if dims.cfgp_enabled and group is dims.cfgp_mesh.get_group():
                        return "cfgp"
                    # Checked before EP: with world_size == ep the EP group is the WORLD group object.
                    if group is dist.group.WORLD:
                        return "world"
                    if dims.ep_enabled and group is dims.moe_mesh["ep"].get_group():
                        return "ep"
                    return "other"

                def spy_all_reduce(
                    tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None, async_op: bool = False
                ) -> Any:
                    record = {
                        "op": {dist.ReduceOp.MAX: "MAX", dist.ReduceOp.MIN: "MIN"}.get(op, str(op)),
                        "group": group_label(group),
                        "group_size": dist.get_world_size(group),
                        "dtype": str(tensor.dtype),
                        "sent": tensor.tolist(),
                        "forwards_before": len(net.calls),
                    }
                    result = real_all_reduce(tensor, op=op, group=group, async_op=async_op)
                    record["value"] = tensor.tolist()
                    reductions.append(record)
                    return result

                def spy_all_gather(
                    tensors: list[torch.Tensor], tensor: torch.Tensor, group: Any = None, async_op: bool = False
                ) -> Any:
                    record = {
                        "op": "GATHER",
                        "group": group_label(group),
                        "group_size": dist.get_world_size(group),
                        "dtype": str(tensor.dtype),
                        "sent": tensor.tolist(),
                        "forwards_before": len(net.calls),
                    }
                    result = real_all_gather(tensors, tensor, group=group, async_op=async_op)
                    record["value"] = [value.tolist() for value in tensors]
                    reductions.append(record)
                    return result

                torch.distributed.all_reduce = spy_all_reduce
                torch.distributed.all_gather = spy_all_gather
                try:
                    latents = _run(executor, request)
                finally:
                    torch.distributed.all_reduce = real_all_reduce
                    torch.distributed.all_gather = real_all_gather
                item.update(
                    forwards=len(net.calls),
                    reductions=reductions,
                    memories=net.memories,
                    restored=all(fn is dispatch_attention for fn in _dispatchers(net)),
                    equal=all(torch.equal(value, other) for value, other in zip(latents, expected, strict=True)),
                    latents=[value.flatten().tolist() for value in latents],
                )
            except Exception as error:  # recorded per scenario so the owning node reports it
                item["error"] = f"{type(error).__name__}: {error}"
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


def _spawn(root: Path, world_size: int, scenarios: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = mp.spawn(_worker, args=(str(root), world_size, scenarios), nprocs=world_size, join=False)
    try:
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"The {world_size}-rank text K/V scenarios did not complete within 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    reports = tuple(json.loads((root / f"rank-{rank}.json").read_text()) for rank in range(world_size))
    assert [report["rank"] for report in reports] == list(range(world_size))
    return reports


@pytest.fixture(scope="module")
def two_rank_reports(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], ...]:
    return _spawn(tmp_path_factory.mktemp("two-rank-text-kv"), 2, _SCENARIOS)


@pytest.fixture(scope="module")
def four_rank_ep_reports(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], ...]:
    return _spawn(tmp_path_factory.mktemp("four-rank-ep-text-kv"), 4, _EP_SCENARIOS)


def _scenario(reports: tuple[dict[str, Any], ...], name: str) -> tuple[dict[str, Any], ...]:
    items = tuple(report["scenarios"][name] for report in reports)
    for item in items:
        assert "error" not in item, item.get("error")
    return items


def _signature(item: dict[str, Any]) -> list[tuple[str, str, str, int]]:
    return [(r["op"], r["group"], r["dtype"], r["forwards_before"]) for r in item["reductions"]]


def _aligned_sequence(group: str, forwards_per_step: int) -> list[tuple[str, str, str, int]]:
    """Request MIN (schedule, batched CFG, CFG parallelism, call count), text-K/V MIN, one gather per solver call and the final all-done gather, on ``group``."""
    return [
        ("MIN", group, "torch.int32", 0),
        ("MIN", group, "torch.uint8", 0),
        *[("GATHER", group, "torch.int32", forwards_per_step * step) for step in range(STEPS)],
        ("GATHER", group, "torch.int32", forwards_per_step * STEPS),
    ]


@pytest.mark.timeout(240)
def test_shard_group_sequence_is_the_two_min_agreements_and_one_gather_per_call(
    two_rank_reports: tuple[dict[str, Any], ...],
) -> None:
    """dp_shard 2, both ranks eligible: the two MINs, a gather before each guided step and the all-done gather."""
    for item in _scenario(two_rank_reports, "dp_shard2"):
        assert _signature(item) == _aligned_sequence("dp_shard", 2)
        values = [r["value"] for r in item["reductions"]]
        # The schedule is allowed, batched CFG and the CFG-parallel split are off, one sampling call; text K/V reuse is on.
        assert values[:2] == [[1, 0, 0, 1, -1], [1]]
        assert values[2:] == [[[1, 0, 0, 0]] * 2] * STEPS + [[[1, 0, 1, 0]] * 2]
        assert item["forwards"] == 2 * STEPS and item["restored"] and item["equal"]
        stacks: dict[int, list[bool]] = {}
        for record in item["memories"]:
            assert record["present"] and record["dispatch"] == "dispatch_attention_with_text_kv_memory"
            stacks.setdefault(record["stack"], []).append(record["gen_only"])
        assert list(stacks.values()) == [[False] + [True] * (STEPS - 1)] * 2


@pytest.mark.timeout(240)
def test_shard_group_min_turns_both_ranks_off_when_one_is_ineligible(
    two_rank_reports: tuple[dict[str, Any], ...],
) -> None:
    """dp_shard 2, rank 1 holds a two-prompt batch: the text-K/V MIN carries 0 to both ranks; no memory, no install."""
    rank0, rank1 = _scenario(two_rank_reports, "dp_shard2_mixed")
    for rank, item in enumerate((rank0, rank1)):
        assert _signature(item) == _aligned_sequence("dp_shard", 2)
        text_kv = item["reductions"][1]
        assert text_kv["sent"] == [int(rank == 0)] and text_kv["value"] == [0]
        assert item["memories"] and all(not record["present"] for record in item["memories"])
        assert all(record["dispatch"] == "dispatch_attention" for record in item["memories"])
        assert item["restored"] and item["equal"]


@pytest.mark.timeout(240)
def test_cfg_parallel_pair_needs_no_agreement_and_each_rank_fills_its_own_branch(
    two_rank_reports: tuple[dict[str, Any], ...],
) -> None:
    """cfgp 2: the pair holds one request, so it makes the same choices without an alignment collective; rank 0
    caches the conditional, rank 1 the unconditional."""
    rank0, rank1 = _scenario(two_rank_reports, "cfgp2")
    for item in (rank0, rank1):
        assert _signature(item) == []
        assert item["forwards"] == STEPS and item["restored"] and item["equal"]
        assert [record["gen_only"] for record in item["memories"]] == [False] + [True] * (STEPS - 1)
        assert len({record["stack"] for record in item["memories"]}) == 1
    assert rank0["latents"] == rank1["latents"]


@pytest.mark.timeout(240)
def test_ep_aligns_over_every_rank(four_rank_ep_reports: tuple[dict[str, Any], ...]) -> None:
    """dp_shard 2 x dp_replicate 2, ep 4, all ranks eligible: every agreement is over all four ranks; every rank caches."""
    for item in _scenario(four_rank_ep_reports, "ep4"):
        assert _signature(item) == _aligned_sequence("world", 2)
        assert item["reductions"][1]["group_size"] == 4 and item["reductions"][1]["value"] == [1]
        assert item["forwards"] == 2 * STEPS and item["restored"] and item["equal"]
        assert all(record["present"] for record in item["memories"])


@pytest.mark.timeout(240)
def test_ep_min_turns_off_a_shard_group_whose_ep_peers_are_ineligible(
    four_rank_ep_reports: tuple[dict[str, Any], ...],
) -> None:
    """Shard group [0, 1] is eligible and [2, 3] is not: the MIN over every rank carries 0 to all four ranks, so no
    rank skips the understanding tower its EP peers run."""
    items = _scenario(four_rank_ep_reports, "ep4_mixed")
    assert [item["reductions"][1]["sent"] for item in items] == [[1], [1], [0], [0]]
    for item in items:
        assert _signature(item) == _aligned_sequence("world", 2)
        assert item["reductions"][1]["value"] == [0]
        assert item["memories"] and all(not record["present"] for record in item["memories"])
        assert all(record["dispatch"] == "dispatch_attention" for record in item["memories"])
        assert item["restored"] and item["equal"]
