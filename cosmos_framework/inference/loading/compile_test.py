# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RF-033-1: the route's compile-switch translation keeps ``OmniInference._get_compile_config``'s semantics
(``packages/cosmos3/cosmos3/inference.py:2866-2878``) and the original entry's effective Dynamo settings
(``model.py:665-667`` -> ``imaginaire/utils/misc.py:500-515`` after ``unified_mot.py:104-105``)."""

from __future__ import annotations

from typing import Any

import pytest

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.inference.loading import compile as compile_module
from cosmos_framework.runtime.backends.torch import configure_torch_compiler

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The route defaults (legacy Omni: compile on, graphs off, block scope, region all, dynamic shapes).
_DEFAULT_SWITCHES: dict[str, Any] = {
    "use_torch_compile": True,
    "use_cuda_graphs": False,
    "cuda_graph_scope": "block",
    "compiled_region": "all",
    "compile_dynamic": True,
}


def _translate(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> tuple[CompileConfig, list[str]]:
    warnings: list[str] = []
    monkeypatch.setattr(compile_module.log, "warning", lambda message, *args, **kwargs: warnings.append(message))
    switches = {**_DEFAULT_SWITCHES, "dp_shard_size": 1, "cp_size": 1, "cfgp_size": 1, **overrides}
    return compile_module.compile_config_from_switches(**switches), warnings


def test_single_rank_mesh_keeps_requested_graphs_without_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    config, warnings = _translate(monkeypatch, use_cuda_graphs=True)
    assert config == CompileConfig(
        enabled=True, use_cuda_graphs=True, cuda_graph_scope="block", compiled_region="all", compile_dynamic=True
    )
    assert warnings == []


@pytest.mark.parametrize(
    "degrees",
    [(2, 1, 1), (1, 2, 1), (1, 1, 2)],
    ids=["dp_shard", "cp", "cfgp"],
)
def test_multi_rank_mesh_drops_requested_graphs_with_one_warning_naming_the_degrees(
    monkeypatch: pytest.MonkeyPatch, degrees: tuple[int, int, int]
) -> None:
    dp_shard_size, cp_size, cfgp_size = degrees
    config, warnings = _translate(
        monkeypatch, use_cuda_graphs=True, dp_shard_size=dp_shard_size, cp_size=cp_size, cfgp_size=cfgp_size
    )
    # The original dropped them silently (inference.py:2872-2873); the warning is the one addition (D2).
    assert config.use_cuda_graphs is False and config.enabled is True
    assert len(warnings) == 1
    assert f"resolved dp_shard_size={dp_shard_size}, cp_size={cp_size}, cfgp_size={cfgp_size}" in warnings[0]
    assert "as the original setup did silently" in warnings[0]


@pytest.mark.parametrize("supported", [True, False])
def test_expert_parallel_graph_mask_survives_device_probe(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    def probe(device: str, *, scope: str) -> bool:
        assert device == "cuda:1"
        return supported

    monkeypatch.setattr(compile_module, "warn_if_triton_ptxas_unsupported", probe)
    config, warnings = _translate(monkeypatch, use_cuda_graphs=True, ep_size=2, device="cuda:1")
    assert config.enabled is supported
    assert not config.use_cuda_graphs
    assert len(warnings) == 1 and "ep_size=2" in warnings[0]


def test_compile_config_carries_cuda_graph_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """The original translation's own test (packages/cosmos3/cosmos3/inference_test.py:389-408 at 06f0163425b):
    the CLI's cuda_graph_scope reaches CompileConfig unchanged; the setup_args namespace became keywords."""
    config, warnings = _translate(
        monkeypatch,
        use_torch_compile=True,
        use_cuda_graphs=True,
        dp_shard_size=1,
        cp_size=1,
        cfgp_size=1,
        compiled_region="language",
        compile_dynamic=True,
        cuda_graph_scope="forward",
    )
    assert config.enabled is True
    assert config.use_cuda_graphs is True
    assert config.cuda_graph_scope == "forward"
    assert warnings == []


def test_graphs_not_requested_never_warn_on_a_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    config, warnings = _translate(monkeypatch, use_cuda_graphs=False, cfgp_size=2)
    assert config.use_cuda_graphs is False and warnings == []


def test_switches_pass_through_and_untouched_fields_keep_the_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    config, warnings = _translate(
        monkeypatch,
        use_torch_compile=False,
        use_cuda_graphs=True,
        cuda_graph_scope="forward",
        compiled_region="language",
        compile_dynamic=False,
    )
    assert warnings == []
    assert (
        config.enabled,
        config.use_cuda_graphs,
        config.cuda_graph_scope,
        config.compiled_region,
        config.compile_dynamic,
    ) == (False, True, "forward", "language", False)
    # The route exposes no switch for these; legacy passed ar_post_saturation_mode's default through.
    defaults = CompileConfig()
    for name in ("ar_post_saturation_mode", "max_autotune_pointwise", "coordinate_descent_tuning"):
        assert getattr(config, name) == getattr(defaults, name), name
    assert config.ar_post_saturation_mode == "default"


@pytest.mark.parametrize("use_cuda_graphs", [False, True])
@pytest.mark.parametrize("degrees", [(1, 1, 1), (2, 1, 1)])
def test_graph_mask_equals_the_original_formula(
    monkeypatch: pytest.MonkeyPatch, use_cuda_graphs: bool, degrees: tuple[int, int, int]
) -> None:
    dp_shard_size, cp_size, cfgp_size = degrees
    config, _ = _translate(
        monkeypatch, use_cuda_graphs=use_cuda_graphs, dp_shard_size=dp_shard_size, cp_size=cp_size, cfgp_size=cfgp_size
    )
    # packages/cosmos3/cosmos3/inference.py:2872-2873, verbatim (dp_replicate_size is not in the check).
    assert config.use_cuda_graphs == (use_cuda_graphs and dp_shard_size * cp_size * cfgp_size == 1)


def test_original_compiler_settings_follow_the_shared_configure_path(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch._dynamo.config as dynamo_config
    import torch.fx.experimental._config as fx_config

    for name in ("recompile_limit", "accumulated_recompile_limit"):
        monkeypatch.setattr(dynamo_config, name, getattr(dynamo_config, name))
    monkeypatch.setattr(fx_config, "use_duck_shape", fx_config.use_duck_shape)
    dynamo_config.recompile_limit = 3
    dynamo_config.accumulated_recompile_limit = 5
    fx_config.use_duck_shape = True

    # The shadow's configure path (parallelize_model): legacy unified_mot.py:104-105's import-time pair.
    configure_torch_compiler()
    assert (dynamo_config.cache_size_limit, dynamo_config.accumulated_cache_size_limit) == (512, 4096)
    assert fx_config.use_duck_shape is True

    # Then legacy before_load_model (model.py:665-667 -> misc.py:500-515): recompile_limit 8, duck shape off.
    compile_module.apply_original_compiler_settings()
    # cache_size_limit and recompile_limit are one setting since PyTorch 2.7: the effective legacy limit is 8.
    assert dynamo_config.recompile_limit == 8 and dynamo_config.cache_size_limit == 8
    assert dynamo_config.accumulated_recompile_limit == 4096 and dynamo_config.accumulated_cache_size_limit == 4096
    assert fx_config.use_duck_shape is False

    # The eager route runs no configure_torch_compiler() first (no parallelize_model call); the settings alone give
    # the same state, as before_load_model ran on every load (model.py:536).
    dynamo_config.recompile_limit = 3
    dynamo_config.accumulated_recompile_limit = 5
    fx_config.use_duck_shape = True
    compile_module.apply_original_compiler_settings()
    assert (dynamo_config.recompile_limit, dynamo_config.accumulated_cache_size_limit, fx_config.use_duck_shape) == (
        8,
        4096,
        False,
    )


def test_the_literal_switches_are_validated_at_construction() -> None:
    # REVIEW L4: the original validated cuda_graph_scope / compiled_region on the setup (pydantic Literal) before any
    # output-directory write; programmatic callers of Inferencer get the same at __init__.
    compile_module.validate_compile_switches("block", "all")
    compile_module.validate_compile_switches("forward", "language")
    with pytest.raises(ValueError, match="cuda_graph_scope"):
        compile_module.validate_compile_switches("graph", "all")
    with pytest.raises(ValueError, match="compiled_region"):
        compile_module.validate_compile_switches("block", "vision")


@pytest.mark.parametrize(
    ("use_torch_compile", "ar_mode"),
    [
        (True, "cuda-graph"),
        (False, "static-compile"),
        (False, "cuda-graph"),
    ],
)
def test_triton_ptxas_fallback_disables_compile_graphs_and_ar_mode(
    monkeypatch: pytest.MonkeyPatch, use_torch_compile: bool, ar_mode: str
) -> None:
    monkeypatch.setattr(compile_module, "warn_if_triton_ptxas_unsupported", lambda *args, **kwargs: False)
    config, _ = _translate(
        monkeypatch,
        use_torch_compile=use_torch_compile,
        use_cuda_graphs=True,
        ar_post_saturation_mode=ar_mode,
        device="cuda:0",
    )
    assert (config.enabled, config.use_cuda_graphs, config.ar_post_saturation_mode) == (False, False, "default")


def test_triton_ptxas_fallback_skips_probe_when_compilation_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        compile_module,
        "warn_if_triton_ptxas_unsupported",
        lambda *args, **kwargs: pytest.fail("must not probe when compilation is not requested"),
    )
    config, _ = _translate(
        monkeypatch,
        use_torch_compile=False,
        use_cuda_graphs=True,
        ar_post_saturation_mode="default",
        device="cuda:0",
    )
    assert (config.enabled, config.use_cuda_graphs, config.ar_post_saturation_mode) == (False, True, "default")


def test_compile_config_from_switches_probes_selected_device_not_ambient_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed_devices: list[Any] = []

    def fake_warn(device: Any = None, *, scope: str) -> bool:
        probed_devices.append(device)
        return device == "cuda:1"

    monkeypatch.setattr(compile_module, "warn_if_triton_ptxas_unsupported", fake_warn)
    # Without an explicit device, compile_config_from_switches defers the probe to the receiver (load_mot_inference)
    # rather than disabling compilation based on an unrelated current CUDA device.
    deferred, _ = _translate(monkeypatch, use_torch_compile=True, use_cuda_graphs=True)
    assert probed_devices == []
    assert (deferred.enabled, deferred.use_cuda_graphs) == (True, True)
    resolved = compile_module.apply_triton_ptxas_compile_fallback(deferred, device="cuda:1")
    assert probed_devices == ["cuda:1"]
    assert (resolved.enabled, resolved.use_cuda_graphs) == (True, True)

    # When the caller supplies the target device directly (e.g. Inferencer.device="cuda:1"), only that device is probed.
    probed_devices.clear()
    direct, _ = _translate(monkeypatch, use_torch_compile=True, use_cuda_graphs=True, device="cuda:1")
    assert probed_devices == ["cuda:1"]
    assert (direct.enabled, direct.use_cuda_graphs) == (True, True)
