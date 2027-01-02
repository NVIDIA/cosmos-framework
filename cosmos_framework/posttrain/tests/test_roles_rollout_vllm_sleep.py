# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""VLLMRollout sleep/wake bookkeeping against a recording fake engine (no vLLM needed)."""

from __future__ import annotations

import shutil
import sys
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.roles.rollout import vllm_weights as weight_compat
from cosmos_framework.posttrain.roles.rollout.vllm import VLLMRollout


class _Engine:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def sleep(self, level: int = 1) -> None:
        self.calls.append(("sleep", level))

    def wake_up(self, tags=None) -> None:
        self.calls.append(("wake_up", tuple(tags) if tags is not None else None))


class _PinnedExecutorEngine(_Engine):
    """Reproduce pinned vLLM's early return when any allocator tag remains asleep."""

    def __init__(self) -> None:
        super().__init__()
        self.sleeping_tags: set[str] = set()

    def sleep(self, level: int = 1) -> None:
        if self.sleeping_tags:
            return
        super().sleep(level)
        self.sleeping_tags = {"weights", "kv_cache"}

    def wake_up(self, tags=None) -> None:
        requested = tuple(tags) if tags is not None else tuple(self.sleeping_tags)
        super().wake_up(requested)
        self.sleeping_tags -= set(requested)


class _DraftEngine(_Engine):
    """Record draft reloads; each worker reports how many draft tensors it loaded.

    ``failures`` makes that many first reloads raise, as a missing file or a bad tensor would.
    """

    def __init__(self, loaded: list[int], failures: int = 0) -> None:
        super().__init__()
        self.loaded = loaded
        self.failures = failures

    def collective_rpc(self, method) -> list[int]:
        self.calls.append(("collective_rpc", method))
        if self.failures:
            self.failures -= 1
            raise OSError("draft checkpoint unreadable")
        return self.loaded


def _rollout(level: int = 1) -> tuple[VLLMRollout, _Engine]:
    engine = _Engine()
    body = VLLMRollout.__new__(VLLMRollout)  # bypass __init__ (which needs a real vllm.LLM)
    body.model = engine
    body._sleep_level = level
    body._asleep_tags = set()
    return body, engine


def _draft_rollout(level: int, loaded: list[int], failures: int = 0) -> tuple[VLLMRollout, _DraftEngine]:
    body, _ = _rollout(level)
    engine = _DraftEngine(loaded, failures)
    body.model = engine
    body._draft_model_path = "/drafts/q3"
    body._draft_reload_pending = False
    return body, engine


@pytest.mark.L0
@pytest.mark.CPU
def test_sleep_is_idempotent_and_uses_the_configured_level():
    body, engine = _rollout(level=2)
    body.sleep()
    body.sleep()
    assert engine.calls == [("sleep", 2)]
    assert body._asleep_tags == {"weights", "kv_cache"}


@pytest.mark.L0
@pytest.mark.CPU
def test_sleep_releases_weights_again_after_a_partial_wake() -> None:
    body, engine = _rollout(level=2)
    body.sleep()
    body.wake_up(("weights",))

    body.sleep()

    assert engine.calls == [
        ("sleep", 2),
        ("wake_up", ("weights",)),
        ("wake_up", ("kv_cache",)),
        ("sleep", 2),
    ]
    assert body._asleep_tags == {"weights", "kv_cache"}


@pytest.mark.L0
@pytest.mark.CPU
def test_partial_cleanup_clears_the_pinned_executor_guard_before_sleeping() -> None:
    body, _ = _rollout(level=2)
    engine = _PinnedExecutorEngine()
    body.model = engine
    body.sleep()
    body.wake_up(("weights",))
    assert body._asleep_tags == engine.sleeping_tags == {"kv_cache"}

    body.sleep()

    assert engine.calls == [
        ("sleep", 2),
        ("wake_up", ("weights",)),
        ("wake_up", ("kv_cache",)),
        ("sleep", 2),
    ]
    assert body._asleep_tags == engine.sleeping_tags == {"weights", "kv_cache"}


@pytest.mark.L0
@pytest.mark.CPU
def test_wake_weights_then_kv_cache_issues_two_partial_wakeups_and_no_repeats():
    body, engine = _rollout()
    body.sleep()
    body.wake_up(("weights",))
    body.wake_up(("weights",))  # already awake: skipped
    assert body._asleep_tags == {"kv_cache"}
    body.wake_up()  # only the still-released region is requested
    assert engine.calls == [("sleep", 1), ("wake_up", ("weights",)), ("wake_up", ("kv_cache",))]
    assert body._asleep_tags == set()
    body.wake_up()  # fully awake: no engine call
    assert len(engine.calls) == 3


@pytest.mark.L0
@pytest.mark.CPU
def test_level2_weights_wake_reloads_the_draft_model_once_before_the_kv_cache_wakes():
    body, engine = _draft_rollout(level=2, loaded=[5, 5])
    body.sleep()
    body.wake_up(("weights",))
    body.wake_up(("weights",))  # already awake: no second reload
    body.wake_up()

    assert engine.calls == [
        ("sleep", 2),
        ("wake_up", ("weights",)),
        ("collective_rpc", weight_compat._vllm_reload_draft_weights),
        ("wake_up", ("kv_cache",)),
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_level1_wake_keeps_the_draft_model_without_a_reload():
    body, engine = _draft_rollout(level=1, loaded=[5])
    body.sleep()
    body.wake_up()

    assert engine.calls == [("sleep", 1), ("wake_up", ("weights", "kv_cache"))]


@pytest.mark.L0
@pytest.mark.CPU
def test_draft_reload_fails_when_no_worker_exposes_a_draft_model():
    body, _ = _draft_rollout(level=2, loaded=[0, 0])
    body.sleep()

    with pytest.raises(RuntimeError, match="no vLLM worker exposes a draft module"):
        body.wake_up(("weights",))


@pytest.mark.L0
@pytest.mark.CPU
def test_failed_draft_reload_blocks_weight_loading_and_generation_until_a_weights_wake_reloads_it():
    """The reload writes into target modules vLLM shares with the draft, so the weight sync must not
    run before a retried reload: it would leave the draft checkpoint's values in the trained target."""
    body, engine = _draft_rollout(level=2, loaded=[5, 5], failures=1)
    body.sleep()
    with pytest.raises(OSError, match="unreadable"):
        body.wake_up(("weights",))

    with pytest.raises(RuntimeError, match="draft model '/drafts/q3' is not loaded"):
        body._require_awake("weights")
    body.wake_up(("kv_cache",))  # no weights requested: the draft is not retried here
    with pytest.raises(RuntimeError, match="draft model '/drafts/q3' is not loaded"):
        body._require_awake()

    body.wake_up(("weights",))  # weights already awake, but the draft is still pending: retry the reload only
    body._require_awake("weights")
    body._require_awake()
    body.wake_up()  # fully awake and reloaded: nothing left to do
    assert engine.calls == [
        ("sleep", 2),
        ("wake_up", ("weights",)),
        ("collective_rpc", weight_compat._vllm_reload_draft_weights),
        ("wake_up", ("kv_cache",)),
        ("collective_rpc", weight_compat._vllm_reload_draft_weights),
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_sleep_after_a_failed_draft_reload_does_not_retry_the_reload():
    body, engine = _draft_rollout(level=2, loaded=[5], failures=1)
    body.sleep()
    with pytest.raises(OSError):
        body.wake_up(("weights",))

    body.sleep()  # the draft is about to be discarded anyway; the next weights wake reloads it
    body.wake_up()

    assert engine.calls == [
        ("sleep", 2),
        ("wake_up", ("weights",)),
        ("collective_rpc", weight_compat._vllm_reload_draft_weights),
        ("wake_up", ("kv_cache",)),
        ("sleep", 2),
        ("wake_up", ("weights", "kv_cache")),
        ("collective_rpc", weight_compat._vllm_reload_draft_weights),
    ]
    body._require_awake()


def _speculative(
    method: str, draft: str, *, quantization: str | None = None, use_mla: bool = False, target_weights: str = ""
) -> SimpleNamespace:
    """The fields of vLLM's resolved ``SpeculativeConfig`` that `_vllm_reloadable_draft_checkpoint` reads."""
    return SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(model=draft, quantization=quantization, use_mla=use_mla),
        target_model_config=SimpleNamespace(model="/ckpt/target", model_weights=target_weights),
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("speculative", "expected"),
    [
        pytest.param(None, None, id="no-speculative-decoding"),
        pytest.param(_speculative("ngram", "ngram"), None, id="ngram-has-no-draft-weights"),
        pytest.param(_speculative("suffix", "suffix"), None, id="suffix-has-no-draft-weights"),
        pytest.param(_speculative("dspark", "/drafts/q3"), "/drafts/q3", id="separate-dspark-draft"),
        pytest.param(_speculative("eagle3", "/drafts/e3"), "/drafts/e3", id="separate-eagle3-draft"),
    ],
)
def test_reloadable_draft_checkpoint_names_a_separate_draft_and_skips_weightless_methods(
    speculative: SimpleNamespace | None, expected: str | None
) -> None:
    assert weight_compat._vllm_reloadable_draft_checkpoint(speculative) == expected


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("speculative", "match"),
    [
        pytest.param(_speculative("mtp", "/ckpt/target"), "from the target checkpoint", id="mtp-in-target"),
        pytest.param(_speculative("dspark", "/ckpt/target"), "from the target checkpoint", id="dspark-in-target"),
        pytest.param(
            _speculative("mtp", "/cache/target", target_weights="/cache/target"),
            "from the target checkpoint",
            id="mtp-in-target-model-weights",
        ),
        pytest.param(_speculative("dspark", "/drafts/q3", quantization="fp8"), "quantized or MLA", id="fp8-draft"),
        pytest.param(_speculative("eagle", "/drafts/mla", use_mla=True), "quantized or MLA", id="mla-draft"),
    ],
)
def test_reloadable_draft_checkpoint_refuses_drafts_a_level2_reload_cannot_restore(
    speculative: SimpleNamespace, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        weight_compat._vllm_reloadable_draft_checkpoint(speculative)


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_draft_reload_skips_workers_without_a_draft_and_refuses_a_directory_without_safetensors(tmp_path):
    no_draft = SimpleNamespace(get_draft_model=lambda: None)
    empty = SimpleNamespace(
        get_draft_model=lambda: object(),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(model=str(tmp_path)))
        ),
    )

    assert weight_compat._vllm_reload_draft_weights(no_draft) == 0
    assert weight_compat._vllm_reload_draft_weights(SimpleNamespace()) == 0
    with pytest.raises(ValueError, match="holds no top-level"):
        weight_compat._vllm_reload_draft_weights(empty)
    # A draft saved only as pytorch_model.bin: the reload reads safetensors alone, so it names the path and refuses.
    torch.save({"fc.weight": torch.ones(2, 3)}, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match=f"{tmp_path}.*holds no top-level \\*\\.safetensors"):
        weight_compat._vllm_reload_draft_weights(empty)


class _RoutedExperts(torch.nn.Module):
    """Stands in for vLLM's ``RoutedExperts``, whose weights vLLM repacks after loading."""


def _fake_draft_loader(monkeypatch) -> None:
    import sys
    from types import ModuleType

    from safetensors.torch import load_file

    def safetensors_weights_iterator(files, use_tqdm_on_load):  # vLLM's signature; reads with safetensors
        assert use_tqdm_on_load is False
        for path in files:
            yield from load_file(path).items()

    weight_utils = ModuleType("vllm.model_executor.model_loader.weight_utils")
    weight_utils.safetensors_weights_iterator = safetensors_weights_iterator
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.weight_utils", weight_utils)
    monkeypatch.setattr(weight_compat, "_vllm_routed_experts_class", lambda: _RoutedExperts)


def _draft_worker(path, draft) -> SimpleNamespace:
    return SimpleNamespace(
        get_draft_model=lambda: draft,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(model=str(path)))
        ),
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_draft_reload_refuses_a_routed_expert_draft_before_loading(tmp_path, monkeypatch):
    """A direct load would write checkpoint-layout experts into storage vLLM repacked for its MoE kernel."""
    from safetensors.torch import save_file

    _fake_draft_loader(monkeypatch)
    loads: list[str] = []

    class _Draft(torch.nn.Module):
        def __init__(self, routed: bool) -> None:
            super().__init__()
            self.mlp = _RoutedExperts() if routed else torch.nn.Linear(3, 2)

        def load_weights(self, weights) -> None:
            loads.extend(name for name, _ in weights)

    dense_names = tmp_path / "dense_names"
    dense_names.mkdir()
    save_file({"layers.0.mlp.w13_weight": torch.ones(2, 3)}, str(dense_names / "model.safetensors"))
    with pytest.raises(ValueError, match="has routed-expert modules \\('mlp'\\)"):
        weight_compat._vllm_reload_draft_weights(_draft_worker(dense_names, _Draft(routed=True)))
    expert_names = tmp_path / "expert_names"
    expert_names.mkdir()
    save_file({"layers.0.mlp.experts.0.up_proj.weight": torch.ones(2, 3)}, str(expert_names / "model.safetensors"))
    with pytest.raises(ValueError, match="has routed-expert tensors \\('layers.0.mlp.experts.0.up_proj.weight'"):
        weight_compat._vllm_reload_draft_weights(_draft_worker(expert_names, _Draft(routed=False)))
    assert loads == []
    assert weight_compat._vllm_reload_draft_weights(_draft_worker(dense_names, _Draft(routed=False))) == 1
    assert loads == ["layers.0.mlp.w13_weight"]


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_draft_reload_streams_every_checkpoint_tensor_into_the_draft(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    _fake_draft_loader(monkeypatch)
    save_file({"fc.weight": torch.ones(2, 3)}, str(tmp_path / "model-00001.safetensors"))
    save_file({"norm.weight": torch.full((3,), 2.0)}, str(tmp_path / "model-00002.safetensors"))
    received: dict[str, torch.Tensor] = {}

    class _Draft(torch.nn.Module):
        def load_weights(self, weights) -> None:
            received.update((name, tensor.clone()) for name, tensor in weights)

    worker = SimpleNamespace(
        get_draft_model=_Draft,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(model=str(tmp_path)))
        ),
    )

    assert weight_compat._vllm_reload_draft_weights(worker) == 2
    assert sorted(received) == ["fc.weight", "norm.weight"]
    assert torch.equal(received["fc.weight"], torch.ones(2, 3))
    assert torch.equal(received["norm.weight"], torch.full((3,), 2.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_draft_reload_reads_the_checkpoint_once_and_then_copies_from_host_memory(tmp_path, monkeypatch):
    """A worker's first reload keeps the tensors the draft owns in host memory; a later reload opens no file."""
    from safetensors.torch import save_file

    _fake_draft_loader(monkeypatch)
    checkpoint = tmp_path / "draft"
    checkpoint.mkdir()
    save_file(
        {"fc.weight": torch.ones(2, 3), "embed_tokens.weight": torch.full((5, 3), 7.0)},
        str(checkpoint / "model.safetensors"),
    )
    yielded: list[torch.Tensor] = []
    reads = {"files": 0}
    loader = sys.modules["vllm.model_executor.model_loader.weight_utils"]
    read_files = loader.safetensors_weights_iterator

    def counting_iterator(files, use_tqdm_on_load):
        reads["files"] += 1
        for name, tensor in read_files(files, use_tqdm_on_load):
            yielded.append(tensor)
            yield name, tensor

    monkeypatch.setattr(loader, "safetensors_weights_iterator", counting_iterator)

    class _Draft(torch.nn.Module):
        """Owns ``fc``; its embedding is the target's, which a reload must not write."""

        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(3, 2, bias=False)
            self.loads: list[list[str]] = []
            self.fail = False

        def owned_weights(self, weights):
            return ((name, tensor) for name, tensor in weights if "embed_tokens" not in name)

        def load_weights(self, weights) -> None:
            if self.fail:
                raise RuntimeError("the load failed")
            named = dict(self.owned_weights(weights))
            self.loads.append(sorted(named))
            self.fc.weight.copy_(named["fc.weight"])

    draft = _Draft()
    worker = _draft_worker(checkpoint, draft)
    # A first reload that fails keeps nothing: the next one reads the checkpoint again.
    draft.fail = True
    with pytest.raises(RuntimeError, match="the load failed"):
        weight_compat._vllm_reload_draft_weights(worker)
    assert not hasattr(worker, weight_compat._DRAFT_HOST_COPY) and reads["files"] == 1
    draft.fail = False
    assert weight_compat._vllm_reload_draft_weights(worker) == 1
    assert reads["files"] == 2 and draft.loads == [["fc.weight"]]
    kept = getattr(worker, weight_compat._DRAFT_HOST_COPY)
    # Host memory holds the draft's own tensor only (24 bytes here), as a copy of what the file's reader yielded.
    assert [name for name, _ in kept] == ["fc.weight"]
    assert sum(tensor.numel() * tensor.element_size() for _, tensor in kept) == 2 * 3 * 4
    assert all(tensor.data_ptr() != read.data_ptr() for _, tensor in kept for read in yielded)

    # The level-2 sleep discarded the device copy; the checkpoint is gone: the reload still restores the draft.
    shutil.rmtree(checkpoint)
    with torch.no_grad():
        draft.fc.weight.zero_()
    assert weight_compat._vllm_reload_draft_weights(worker) == 1
    assert reads["files"] == 2
    assert torch.equal(draft.fc.weight, torch.ones(2, 3)) and draft.loads == [["fc.weight"]] * 2
    records = getattr(worker, weight_compat._DRAFT_RELOADS)
    assert [(record["source"], record["tensors"], record["bytes"]) for record in records] == [
        ("checkpoint", 1, 24),
        ("host memory", 1, 24),
    ]
    assert all(record["seconds"] >= 0 for record in records)
    # A worker without the copy (another worker, a restarted one) falls back to the file, which is gone here.
    with pytest.raises(ValueError, match="holds no top-level"):
        weight_compat._vllm_reload_draft_weights(_draft_worker(checkpoint, draft))


@pytest.mark.L0
@pytest.mark.CPU
def test_wake_up_rejects_unknown_tags():
    body, _ = _rollout()
    body.sleep()
    with pytest.raises(ValueError, match="unknown vLLM wake_up tags"):
        body.wake_up(("activations",))


@pytest.mark.L0
@pytest.mark.CPU
def test_generate_and_weight_loading_refuse_a_sleeping_engine():
    body, _ = _rollout()
    body.sleep()
    with pytest.raises(RuntimeError, match="released; call wake_up"):
        body.generate([], group=1)
    with pytest.raises(RuntimeError, match="weights"):
        body._engine_sink({})
    body.wake_up(("weights",))
    # Weights resident is enough for loading; generation still needs the KV cache.
    with pytest.raises(RuntimeError, match="kv_cache"):
        body.generate([], group=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_init_rejects_an_invalid_sleep_level():
    class _Packer:
        def adds_special_tokens(self) -> bool:
            return False

    with pytest.raises(ValueError, match="sleep_level"):
        VLLMRollout(object(), packer=_Packer(), sleep_level=3)
