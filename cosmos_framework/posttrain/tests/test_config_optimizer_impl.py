# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""L0 tests for `OptimizerConfig.impl` — torch KERNEL selection, cosmos-rl's `optm_impl`.

`name` and `impl` are two axes and the whole point of this field is that they stay separate:
`name` picks the optimizer CLASS, `impl` picks the torch kernel for `adamw`. cosmos-rl's
`optm_impl="fused"` means "pass `fused=True` to `torch.optim.AdamW`", NOT "use apex" — the GSM8K
recipe originally read that TOML row as `name="fusedadam"` and thereby swapped the optimizer class
against the reference. These tests pin the distinction so it cannot regress.

The CPU tests are torch-free (schema only). The one test that builds a real optimizer is marked
GPU-free but requires torch, so it lives at the bottom and is skipped when torch is absent.
"""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.config.rl import OPTIMIZER_IMPLS, OptimizerConfig


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("impl", OPTIMIZER_IMPLS)
def test_every_cosmos_rl_impl_value_is_accepted(impl):
    """The accepted set is cosmos-rl's `optm_impl` choices verbatim, so a TOML row ports 1:1."""
    assert OptimizerConfig(impl=impl).impl == impl


@pytest.mark.L0
@pytest.mark.CPU
def test_unknown_impl_is_rejected_at_config_load():
    with pytest.raises(ValueError, match="must be one of"):
        OptimizerConfig(impl="fusedd")


@pytest.mark.L0
@pytest.mark.CPU
def test_impl_with_fusedadam_is_rejected_rather_than_silently_dropped():
    """The fused Adam has neither a `fused` nor a `foreach` argument.

    Accepting the combination would leave the run reporting a kernel it never used — the same
    "knob the layers below refuse to honor" failure this repo names elsewhere.
    """
    with pytest.raises(ValueError, match="applies only to"):
        OptimizerConfig(name="fusedadam", impl="fused")

    # ...but fusedadam WITHOUT impl stays valid: the Transformer Engine path is unaffected by this field.
    assert OptimizerConfig(name="fusedadam").impl == ""


@pytest.mark.L0
@pytest.mark.CPU
def test_build_optimizer_passes_only_the_requested_kernel_flag():
    """`build_optimizer` must send the requested flag and NOTHING else.

    Sending the unrequested one as `False` would pin a kernel the config never asked for; sending
    neither (the `""` case) is what preserves today's behaviour.
    """
    torch = pytest.importorskip("torch")

    net = torch.nn.Linear(4, 4)
    from cosmos_framework.posttrain.config.build import build_optimizer

    # "" -> torch's own default for both flags.
    defaults = build_optimizer(net, OptimizerConfig()).param_groups[0]
    assert defaults.get("fused") in (None, False)

    assert build_optimizer(net, OptimizerConfig(impl="foreach")).param_groups[0]["foreach"] is True
    assert build_optimizer(net, OptimizerConfig(impl="for-loop")).param_groups[0]["foreach"] is False
    # `fused=True` needs CUDA params; on CPU torch raises, which still proves the flag was passed.
    if torch.cuda.is_available():
        cuda_net = torch.nn.Linear(4, 4).cuda()
        assert build_optimizer(cuda_net, OptimizerConfig(impl="fused")).param_groups[0]["fused"] is True


@pytest.mark.L0
@pytest.mark.CPU
def test_fusedadam_impl_defaults_to_te_and_keeps_apex_explicit() -> None:
    """For `name="fusedadam"` the field names the IMPLEMENTATION, not a torch kernel: the framework's Transformer
    Engine FusedAdam ("te", what "" means) or, named explicitly, the deprecated apex wrapper kept as the
    compatibility route of existing jobs."""
    from cosmos_framework.posttrain.config.rl import DEPRECATED_FUSEDADAM_IMPL, FUSEDADAM_IMPLS

    assert FUSEDADAM_IMPLS == ("te", "apex") and DEPRECATED_FUSEDADAM_IMPL == "apex"
    assert OptimizerConfig(name="fusedadam").impl == ""
    assert OptimizerConfig(name="fusedadam", impl="te", checkpoint_master_weights=True).impl == "te"
    assert OptimizerConfig(name="fusedadam", impl="apex").impl == "apex"
    with pytest.raises(ValueError, match="with name='fusedadam' impl must be one of"):
        OptimizerConfig(name="fusedadam", impl="foreach")
    # The other classes still have no such knob.
    with pytest.raises(ValueError, match="applies only to"):
        OptimizerConfig(name="muon", impl="fused")


@pytest.mark.L0
@pytest.mark.CPU
def test_continuation_identity_folds_the_fusedadam_implementation_spelling() -> None:
    """The resume identities (framework SFT, joint PPO, explicit-batch NFT) record `fusedadam` without its
    implementation spelling: `""`, `"te"` and `"apex"` all read back as the historical `""`, so a run that recorded
    the implicit apex default continues on the TE default or an explicit apex. Other classes keep their kernel."""
    from dataclasses import asdict

    from cosmos_framework.posttrain.config.rl import continuation_optimizer_identity

    folded = [
        continuation_optimizer_identity(OptimizerConfig(name="fusedadam", impl=impl)) for impl in ("", "te", "apex")
    ]
    assert folded[0] == folded[1] == folded[2] == asdict(OptimizerConfig(name="fusedadam"))
    # A stored identity (already a mapping) folds the same way.
    assert continuation_optimizer_identity(asdict(OptimizerConfig(name="fusedadam", impl="te"))) == folded[0]
    kernel = continuation_optimizer_identity(OptimizerConfig(name="adamw", impl="fused"))
    assert kernel == asdict(OptimizerConfig(name="adamw", impl="fused")) and kernel["impl"] == "fused"
    assert continuation_optimizer_identity(OptimizerConfig(name="fusedadam", lr=2e-5)) != folded[0]

    # The stored side of a comparison nests the record (joint PPO under its recipe identity, online NFT inside the
    # objective identity): the tree folder reaches it wherever it sits and leaves everything else as stored.
    from cosmos_framework.posttrain.config.rl import fold_continuation_identity

    stored = {
        "version": 1,
        "objective": {"optimizer": asdict(OptimizerConfig(name="fusedadam", impl="te")), "reward": {"name": "x"}},
        "collection": {
            "recipe": {"algorithm": "joint-ppo-v3", "optimizer": asdict(OptimizerConfig(name="fusedadam", impl="apex"))}
        },
        "kernel": asdict(OptimizerConfig(name="adamw", impl="fused")),
        "seeds": (1, 2),
    }
    expected = {
        "version": 1,
        "objective": {"optimizer": folded[0], "reward": {"name": "x"}},
        "collection": {"recipe": {"algorithm": "joint-ppo-v3", "optimizer": folded[0]}},
        "kernel": kernel,
        "seeds": (1, 2),
    }
    assert fold_continuation_identity(stored) == expected
    assert fold_continuation_identity(expected) == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_build_optimizer_dispatches_fusedadam_to_the_framework_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`name="fusedadam"` builds the framework's FusedAdam for `impl="te"` and for the default alike, with fp32
    masters, capturable, and the masters-in-state switch wired to `checkpoint_master_weights`; only an explicit
    `impl="apex"` still takes posttrain's wrapper, with a deprecation warning. Both implementations need a GPU, so
    stand-ins record the construction."""
    import sys
    import types

    torch = pytest.importorskip("torch")
    from cosmos_framework.posttrain.config.build import build_optimizer

    built: list[tuple[str, dict]] = []

    def stand_in(name):
        class _FusedAdam:
            def __init__(self, params, **kwargs):
                built.append((name, kwargs))

        return _FusedAdam

    monkeypatch.setitem(
        sys.modules,
        "cosmos_framework.trainer.optimization.fused_adam",
        types.SimpleNamespace(FusedAdam=stand_in("te")),
    )
    monkeypatch.setitem(
        sys.modules, "cosmos_framework.posttrain.utils.fused_adam", types.SimpleNamespace(FusedAdam=stand_in("apex"))
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        "cosmos_framework.posttrain.config.build.logger.warning", lambda message: warnings.append(message)
    )
    model = torch.nn.Linear(4, 4)
    build_optimizer(model, OptimizerConfig(name="fusedadam", impl="te", lr=1e-5, checkpoint_master_weights=True))
    build_optimizer(model, OptimizerConfig(name="fusedadam", lr=1e-5))
    assert not warnings
    build_optimizer(model, OptimizerConfig(name="fusedadam", impl="apex", lr=1e-5))
    assert [name for name, _ in built] == ["te", "te", "apex"]
    assert len(warnings) == 1 and "deprecated apex implementation" in warnings[0]
    explicit, default, apex = (kwargs for _, kwargs in built)
    assert (
        explicit["master_weights"] is True and explicit["masters_in_state"] is True and explicit["capturable"] is True
    )
    assert default["master_weights"] is True and default["masters_in_state"] is False and default["capturable"] is True
    assert apex["master_weights"] is True and apex["masters_in_state"] is False and apex["capturable"] is True
    assert explicit["lr"] == default["lr"] == apex["lr"] == 1e-5 and default["betas"] == apex["betas"] == (0.9, 0.999)
