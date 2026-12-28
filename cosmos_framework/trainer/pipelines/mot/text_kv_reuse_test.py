# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests of the request-local text K/V reuse policy (RF-033-2 B) on synthetic inputs.

The parallelism table is the legacy ``omni_mot_model_test.py:1269-1312 test_text_kv_reuse_parallelism_eligibility``
ported to the module function; the rest pins each predicate condition, the uint8 MIN agreement, the identity-keyed
per-call selection, the install / restore scope and the declared narrowing D-B1. The real gloo reductions and the
executor's collective order are pinned by ``generate_latents_text_kv_test.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.model.mot import inference_text_kv_memory as memory_module
from cosmos_framework.model.mot.attention.mot_attention import dispatch_attention
from cosmos_framework.runtime.assembly import TextKVMemoryBindings, text_kv_memory_bindings
from cosmos_framework.trainer.pipelines.mot import text_kv_reuse

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

LAYERS = 3


def _config(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = dict(joint_attn_implementation="two_way", video_temporal_causal=False, sound_gen=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def _data(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = dict(batch_size=1, num_vision_items_per_sample=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def _plans(count: int = 1, *, has_sound: bool = False) -> list[SimpleNamespace]:
    return [SimpleNamespace(has_sound=has_sound) for _ in range(count)]


class _Attention:
    def __init__(self) -> None:
        self.dispatch_attention_fn = dispatch_attention


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _StackedNet(torch.nn.Module):
    """A network exposing the decoder stack the installer rewires (``language_model.model.layers``)."""

    def __init__(self, layers: int = LAYERS) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(()))
        self.language_model = SimpleNamespace(model=SimpleNamespace(layers=[_Layer() for _ in range(layers)]))


def _dispatchers(net: torch.nn.Module) -> list[Any]:
    return [layer.self_attn.dispatch_attention_fn for layer in net.language_model.model.layers]


def _pipeline(net: torch.nn.Module, parallel_dims: Any = None, **config: Any) -> SimpleNamespace:
    return SimpleNamespace(net=net, config=_config(**config), parallel_dims=parallel_dims, device=torch.device("cpu"))


def _request(
    net: torch.nn.Module,
    *,
    guidance: float = 1.5,
    batched_cfg: bool = False,
    data: Any = None,
    plans: Any = None,
    shard_group: Any = None,
    cfgp_group: Any = None,
    ep_group: Any = None,
    parallel_dims: Any = None,
) -> tuple[text_kv_reuse.TextKVReuse, list[list[int]], list[list[int]]]:
    cond_tokens, uncond_tokens = [[5, 6, 7]], [[5, 2]]
    reuse = text_kv_reuse.request_reuse(
        _pipeline(net, parallel_dims),
        plans if plans is not None else _plans(),
        data if data is not None else _data(),
        cond_tokens=cond_tokens,
        uncond_tokens=uncond_tokens,
        guidance=guidance,
        batched_cfg=batched_cfg,
        shard_group=shard_group,
        cfgp_group=cfgp_group,
        ep_group=ep_group,
    )
    return reuse, cond_tokens, uncond_tokens


class _ReduceSpy:
    """Stands in for ``torch.distributed.all_reduce``: records each call and leaves ``value`` in the tensor."""

    def __init__(self, value: int = 1) -> None:
        self.calls: list[dict[str, Any]] = []
        self.value = value

    def __call__(self, tensor: torch.Tensor, op: Any = None, group: Any = None, async_op: bool = False) -> None:
        self.calls.append({"op": op, "group": group, "dtype": tensor.dtype, "sent": tensor.tolist()})
        tensor.fill_(self.value)


# ---- the predicates ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cp_enabled", "cfgp_enabled", "dp_shard_enabled", "expected"),
    [
        (False, False, False, True),
        (False, True, False, True),
        (True, False, False, False),
        (False, False, True, True),
        (False, True, True, True),
    ],
)
def test_text_kv_reuse_parallelism_eligibility(
    cp_enabled: bool,
    cfgp_enabled: bool,
    dp_shard_enabled: bool,
    expected: bool,
) -> None:
    """The legacy table (omni_mot_model_test.py:1269-1312): CP alone excludes the cache."""
    parallel_dims = SimpleNamespace(cp_enabled=cp_enabled, cfgp_enabled=cfgp_enabled, dp_shard_enabled=dp_shard_enabled)
    assert (
        text_kv_reuse.can_reuse_text_kv(
            _config(),
            parallel_dims,
            [SimpleNamespace(has_sound=False)],
            _data(),
            reuse_pack_templates=True,
            has_velocity_postprocess=False,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("name", "config", "plans", "data", "flags", "expected"),
    [
        ("eligible", {}, _plans(), _data(), {}, True),
        ("no_parallel_dims_is_eligible", {}, _plans(), _data(), {"parallel_dims": None}, True),
        ("velocity_postprocess", {}, _plans(), _data(), {"has_velocity_postprocess": True}, False),
        ("no_pack_templates", {}, _plans(), _data(), {"reuse_pack_templates": False}, False),
        ("three_way", {"joint_attn_implementation": "three_way"}, _plans(), _data(), {}, False),
        ("multiview", {"joint_attn_implementation": "multiview"}, _plans(), _data(), {}, False),
        ("temporal_causal", {"video_temporal_causal": True}, _plans(), _data(), {}, False),
        ("sound_in_plan", {"sound_gen": True}, _plans(has_sound=True), _data(), {}, False),
        ("sound_model_without_sound_plan", {"sound_gen": True}, _plans(), _data(), {}, True),
        ("batch_of_two", {}, _plans(), _data(batch_size=2), {}, False),
        ("two_plans", {}, _plans(2), _data(), {}, False),
        ("multi_vision_items", {}, _plans(), _data(num_vision_items_per_sample=[2]), {}, False),
    ],
)
def test_text_kv_eligibility_conditions(
    name: str, config: dict[str, Any], plans: list[Any], data: Any, flags: dict[str, Any], expected: bool
) -> None:
    options = {"reuse_pack_templates": True, "has_velocity_postprocess": False}
    parallel_dims = flags.pop("parallel_dims", SimpleNamespace(cp_enabled=False))
    options.update(flags)
    assert text_kv_reuse.can_reuse_text_kv(_config(**config), parallel_dims, plans, data, **options) is expected, name


@pytest.mark.parametrize(
    ("name", "config", "plans", "data", "expected"),
    [
        ("reusable", {}, _plans(), _data(), True),
        ("multi_vision_items", {}, _plans(), _data(num_vision_items_per_sample=[2]), False),
        ("temporal_causal", {"video_temporal_causal": True}, _plans(), _data(), False),
        ("sound_in_plan", {"sound_gen": True}, _plans(has_sound=True), _data(), False),
        ("sound_model_without_sound_plan", {"sound_gen": True}, _plans(), _data(), True),
        ("batch_of_two_is_a_text_kv_condition_only", {}, _plans(), _data(batch_size=2), True),
    ],
)
def test_pack_template_predicate(
    name: str, config: dict[str, Any], plans: list[Any], data: Any, expected: bool
) -> None:
    assert text_kv_reuse.can_reuse_pack_templates(_config(**config), plans, data) is expected, name


def test_template_conditions_are_a_subset_of_the_text_kv_conditions() -> None:
    """Whatever fails the template predicate also fails the text-KV predicate on its own checks."""
    for config, plans, data in (
        (_config(), _plans(), _data(num_vision_items_per_sample=[2])),
        (_config(video_temporal_causal=True), _plans(), _data()),
        (_config(sound_gen=True), _plans(has_sound=True), _data()),
    ):
        assert text_kv_reuse.can_reuse_pack_templates(config, plans, data) is False
        assert (
            text_kv_reuse.can_reuse_text_kv(
                config, None, plans, data, reuse_pack_templates=True, has_velocity_postprocess=False
            )
            is False
        )


# ---- the MIN agreement ---------------------------------------------------------------------------------------


def test_all_group_ranks_allow_without_a_group_is_the_local_value(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _ReduceSpy()
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    assert text_kv_reuse.all_group_ranks_allow(True, None, "cpu") is True
    assert text_kv_reuse.all_group_ranks_allow(False, None, "cpu") is False
    assert spy.calls == []


def test_all_group_ranks_allow_issues_one_uint8_min_on_the_group(monkeypatch: pytest.MonkeyPatch) -> None:
    group = object()
    spy = _ReduceSpy(value=0)
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    assert text_kv_reuse.all_group_ranks_allow(True, group, "cpu") is False  # a peer vetoed
    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["op"] is torch.distributed.ReduceOp.MIN
    assert call["group"] is group and call["dtype"] is torch.uint8 and call["sent"] == [1]


# ---- request setup: stacks, selection, scope ------------------------------------------------------------------


def test_bindings_are_the_model_module_callables() -> None:
    bindings = text_kv_memory_bindings()
    assert isinstance(bindings, TextKVMemoryBindings)
    assert bindings.make_cache is memory_module.make_inference_text_kv_cache
    assert bindings.memory_state is memory_module.InferenceTextKVMemoryState
    assert bindings.install_dispatch is memory_module.install_inference_memory_attention_dispatch
    assert bindings.restore_dispatch is memory_module.restore_inference_attention_dispatch


@pytest.mark.parametrize(
    ("guidance", "batched_cfg", "expect_uncond", "expect_batched"),
    [(1.5, False, True, False), (1.0, False, False, False), (1.5, True, False, True), (1.0, True, False, True)],
)
def test_request_reuse_allocates_one_stack_per_branch(
    guidance: float, batched_cfg: bool, expect_uncond: bool, expect_batched: bool
) -> None:
    reuse, _, _ = _request(_StackedNet(), guidance=guidance, batched_cfg=batched_cfg)
    assert reuse.eligible and reuse.layer_count == LAYERS
    assert reuse.cond_cache is not None and len(reuse.cond_cache) == LAYERS
    assert all(isinstance(cache, memory_module.UndKVCache) for cache in reuse.cond_cache)
    assert (reuse.uncond_cache is not None) is expect_uncond
    assert (reuse.batched_cache is not None) is expect_batched


def test_memory_for_keys_by_token_list_identity() -> None:
    reuse, cond_tokens, uncond_tokens = _request(_StackedNet(), guidance=1.5)
    selected = reuse.memory_for(cond_tokens)
    assert set(selected) == {"memory"}
    state = selected["memory"]
    assert isinstance(state, memory_module.InferenceTextKVMemoryState)
    assert state._text_kv_cache is reuse.cond_cache
    # A fresh state per call over the same stack, as the original built one per forward.
    again = reuse.memory_for(cond_tokens)["memory"]
    assert again is not state and again._text_kv_cache is reuse.cond_cache
    assert reuse.memory_for(uncond_tokens)["memory"]._text_kv_cache is reuse.uncond_cache
    # Equal but distinct token lists (the doubled batched list, any copy) select nothing, as ``is`` did.
    assert reuse.memory_for(list(cond_tokens)) == {}
    assert reuse.memory_for(cond_tokens + uncond_tokens) == {}
    assert reuse.batched_memory() == {}


def test_unconditional_stack_is_created_lazily_when_guidance_is_one() -> None:
    reuse, _, uncond_tokens = _request(_StackedNet(), guidance=1.0)
    assert reuse.uncond_cache is None
    state = reuse.memory_for(uncond_tokens)["memory"]
    assert reuse.uncond_cache is not None and len(reuse.uncond_cache) == LAYERS
    assert state._text_kv_cache is reuse.uncond_cache
    assert reuse.memory_for(uncond_tokens)["memory"]._text_kv_cache is reuse.uncond_cache  # not recreated


def test_batched_memory_wraps_the_shared_stack() -> None:
    reuse, cond_tokens, uncond_tokens = _request(_StackedNet(), guidance=1.5, batched_cfg=True)
    assert reuse.batched_memory()["memory"]._text_kv_cache is reuse.batched_cache
    assert reuse.memory_for(cond_tokens)["memory"]._text_kv_cache is reuse.cond_cache
    # The sequential unconditional stack is not pre-allocated on the fused path; a forced sequential branch still
    # gets one lazily.
    assert reuse.uncond_cache is None
    assert reuse.memory_for(uncond_tokens)["memory"]._text_kv_cache is reuse.uncond_cache


def test_installed_swaps_every_layer_and_restores_on_exit_and_on_error() -> None:
    net = _StackedNet()
    reuse, _, _ = _request(net)
    with reuse.installed():
        assert all(fn is memory_module.dispatch_attention_with_text_kv_memory for fn in _dispatchers(net))
    assert all(fn is dispatch_attention for fn in _dispatchers(net))
    with pytest.raises(RuntimeError, match="injected"):
        with reuse.installed():
            assert all(fn is memory_module.dispatch_attention_with_text_kv_memory for fn in _dispatchers(net))
            raise RuntimeError("injected")
    assert all(fn is dispatch_attention for fn in _dispatchers(net))


def test_installed_refuses_a_foreign_dispatcher_and_leaves_nothing_installed() -> None:
    net = _StackedNet()

    def context_parallel_dispatch(*values: Any, **options: Any) -> Any:
        raise AssertionError("never called")

    net.language_model.model.layers[1].self_attn.dispatch_attention_fn = context_parallel_dispatch
    reuse, _, _ = _request(net)
    with pytest.raises(RuntimeError, match="Cannot install memory-aware attention dispatch"):
        with reuse.installed():
            raise AssertionError("the scope must not be entered")
    assert _dispatchers(net) == [dispatch_attention, context_parallel_dispatch, dispatch_attention]


def test_collectives_run_on_the_shard_group_then_the_cfg_parallel_group(monkeypatch: pytest.MonkeyPatch) -> None:
    shard_group, cfgp_group = object(), object()
    spy = _ReduceSpy(value=1)
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    reuse, _, _ = _request(_StackedNet(), shard_group=shard_group, cfgp_group=cfgp_group)
    assert reuse.eligible
    assert [call["group"] for call in spy.calls] == [shard_group, cfgp_group]
    assert all(call["op"] is torch.distributed.ReduceOp.MIN and call["dtype"] is torch.uint8 for call in spy.calls)
    assert [call["sent"] for call in spy.calls] == [[1], [1]]


def test_collectives_end_with_the_ep_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """An EP group can span several shard groups: its peers agree after the shard group and the CFG-parallel pair."""
    shard_group, cfgp_group, ep_group = object(), object(), object()
    spy = _ReduceSpy(value=1)
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    reuse, _, _ = _request(_StackedNet(), shard_group=shard_group, cfgp_group=cfgp_group, ep_group=ep_group)
    assert reuse.eligible
    assert [call["group"] for call in spy.calls] == [shard_group, cfgp_group, ep_group]
    assert all(call["op"] is torch.distributed.ReduceOp.MIN and call["dtype"] is torch.uint8 for call in spy.calls)


def test_an_ep_peer_veto_turns_an_eligible_rank_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shard group agrees, but a rank of another shard group in the same EP group cannot reuse: nobody does."""
    shard_group, ep_group = object(), object()

    def all_reduce(tensor: torch.Tensor, op: Any = None, group: Any = None, async_op: bool = False) -> None:
        if group is ep_group:
            tensor.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    reuse, cond_tokens, _ = _request(_StackedNet(), shard_group=shard_group, ep_group=ep_group)
    assert not reuse.eligible and reuse.memory_for(cond_tokens) == {}


def test_ineligible_request_still_agrees_with_both_groups_and_is_inert(monkeypatch: pytest.MonkeyPatch) -> None:
    shard_group, cfgp_group = object(), object()
    spy = _ReduceSpy(value=0)
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    net = _StackedNet()
    reuse, cond_tokens, uncond_tokens = _request(
        net, data=_data(batch_size=2), shard_group=shard_group, cfgp_group=cfgp_group
    )
    # The original issues both reductions whenever the group exists, whatever the local verdict.
    assert [call["group"] for call in spy.calls] == [shard_group, cfgp_group]
    assert [call["sent"] for call in spy.calls] == [[0], [0]]
    assert not reuse.eligible and reuse.bindings is None and reuse.layer_count == LAYERS
    assert reuse.memory_for(cond_tokens) == {} and reuse.memory_for(uncond_tokens) == {}
    assert reuse.batched_memory() == {}
    with reuse.installed():
        assert all(fn is dispatch_attention for fn in _dispatchers(net))


def test_a_peer_veto_turns_an_eligible_rank_off(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _ReduceSpy(value=0)
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    reuse, cond_tokens, _ = _request(_StackedNet(), shard_group=object())
    assert spy.calls[0]["sent"] == [1] and not reuse.eligible
    assert reuse.memory_for(cond_tokens) == {}


# ---- D-B1: a network without the decoder stack ------------------------------------------------------------------


def test_network_without_a_decoder_stack_is_ineligible_before_any_collective(monkeypatch: pytest.MonkeyPatch) -> None:
    """Declared narrowing D-B1: no decoder stack -> no reduction, no install, one warning per process."""
    warnings: list[str] = []
    monkeypatch.setattr(text_kv_reuse, "_UNBOUND_WARNED", False)
    monkeypatch.setattr(text_kv_reuse, "log", SimpleNamespace(warning=warnings.append))
    spy = _ReduceSpy()
    monkeypatch.setattr(torch.distributed, "all_reduce", spy)
    net = torch.nn.Linear(2, 2)
    assert text_kv_reuse.decoder_layers(net) is None
    reuse, cond_tokens, uncond_tokens = _request(net, shard_group=object(), cfgp_group=object())
    assert spy.calls == []
    assert not reuse.eligible and reuse.layer_count == 0 and reuse.bindings is None
    assert reuse.memory_for(cond_tokens) == {} and reuse.memory_for(uncond_tokens) == {}
    assert reuse.batched_memory() == {}
    with reuse.installed():
        pass
    assert len(warnings) == 1 and "language_model.model.layers" in warnings[0] and "Linear" in warnings[0]
    _request(net, shard_group=object())
    assert len(warnings) == 1  # once per process


def test_decoder_layers_follows_the_installer_path() -> None:
    net = _StackedNet(2)
    assert text_kv_reuse.decoder_layers(net) is net.language_model.model.layers
    assert text_kv_reuse.decoder_layers(SimpleNamespace(language_model=SimpleNamespace())) is None


# ---- import boundary of the policy ------------------------------------------------------------------------------


def test_policy_and_executor_import_no_model_module() -> None:
    """Trainer code reaches the memory module only through ``cosmos_framework.runtime.assembly.text_kv_memory_bindings``."""
    root = Path(text_kv_reuse.__file__).parent
    for name in ("text_kv_reuse.py", "executor.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("cosmos_framework.model"), (
                    name,
                    node.module,
                )
            elif isinstance(node, ast.Import):
                assert not any(
                    alias.name.startswith("cosmos_framework.model") for alias in node.names
                ), name
    source = (root / "text_kv_reuse.py").read_text(encoding="utf-8")
    assert (
        "from cosmos_framework.runtime.assembly import TextKVMemoryBindings, text_kv_memory_bindings"
        in source
    )


@pytest.mark.parametrize(("method", "expected"), [("none", True), ("rotary_cape", False)])
def test_pose_cache_eligibility_in_both_samplers(method: str, expected: bool) -> None:
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

    config = _config(camera_pose=SimpleNamespace(method=method))
    pipeline = SimpleNamespace(config=config, parallel_dims=None)
    options = dict(reuse_pack_templates=True, has_velocity_postprocess=False)
    assert text_kv_reuse.can_reuse_text_kv(config, None, _plans(), _data(), **options) is expected
    host = SimpleNamespace(pipeline=pipeline)
    assert MoTPipelineExecutor._can_reuse_inference_text_kv(host, _plans(), _data(), **options) is expected
