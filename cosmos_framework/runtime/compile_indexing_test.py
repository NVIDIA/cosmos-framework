# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The compatibility patch keeps the first compiled vision graph free of int32 guards."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import sympy
import torch._inductor.utils as utils
from torch._inductor.codegen import simd, triton_utils
from torch._inductor.virtualized import V

from cosmos_framework.runtime import compile_indexing
from cosmos_framework.runtime.compile_indexing import enable_avoid_32bit_indexing_guards

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Sizes:
    shape_env: object

    def __init__(self) -> None:
        self.shape_env = type("Env", (), {"has_guarding_hint": lambda self, expr: True})()

    def statically_known_true(self, expr: object) -> bool:
        return expr is sympy.true

    def guarding_hint_or_throw(self, expr: Any) -> int:
        return int(expr)


class _Graph:
    sizevars: _Sizes

    def __init__(self) -> None:
        self.sizevars = _Sizes()


def test_compatibility_patch_avoids_dynamic_guard_and_preserves_static_choice() -> None:
    import torch._inductor.config as config

    if hasattr(config, "avoid_32bit_indexing_guards"):
        pytest.skip("This build has the native flag")
    if not compile_indexing.supports_avoid_32bit_indexing_guards():
        pytest.skip("Compatibility patch requires a verified NVIDIA PyTorch helper")
    original = utils.expr_fits_within_32bit
    try:
        enable_avoid_32bit_indexing_guards()
        enable_avoid_32bit_indexing_guards()  # repeated model construction is safe
        assert utils.expr_fits_within_32bit is simd.expr_fits_within_32bit
        assert utils.expr_fits_within_32bit is triton_utils.expr_fits_within_32bit
        with V.set_graph_handler(cast(Any, _Graph())):
            assert not utils.expr_fits_within_32bit(sympy.Symbol("patches", positive=True) * 3456)
            assert utils.expr_fits_within_32bit(sympy.Integer(512))
            assert not utils.expr_fits_within_32bit(sympy.Integer(2**31 + 1))
    finally:
        utils.expr_fits_within_32bit = original
        simd.expr_fits_within_32bit = original
        triton_utils.expr_fits_within_32bit = original


def test_native_flag_and_conflicting_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    native_config = SimpleNamespace(assume_32bit_indexing=False, avoid_32bit_indexing_guards=False)
    monkeypatch.setattr(compile_indexing, "inductor_config", native_config)
    enable_avoid_32bit_indexing_guards()
    assert native_config.avoid_32bit_indexing_guards

    native_config.assume_32bit_indexing = True
    with pytest.raises(RuntimeError, match="conflicts with assume_32bit_indexing"):
        enable_avoid_32bit_indexing_guards()


def test_torch_210_without_indexing_options_is_eager_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compile_indexing, "inductor_config", SimpleNamespace())
    monkeypatch.setattr(compile_indexing.torch, "__version__", "2.10.0a0+b558c986e8.nv25.11")
    assert not compile_indexing.supports_avoid_32bit_indexing_guards()
    with pytest.raises(RuntimeError, match="Unsupported PyTorch indexing helper"):
        enable_avoid_32bit_indexing_guards()


def test_reasoner_default_requires_supported_indexing_build(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SimpleNamespace(assume_32bit_indexing=False)
    monkeypatch.setattr(compile_indexing, "inductor_config", config)

    def original(expr: object) -> object:
        return expr

    monkeypatch.setattr(utils, "expr_fits_within_32bit", original)
    monkeypatch.setattr(simd, "expr_fits_within_32bit", original)
    monkeypatch.setattr(triton_utils, "expr_fits_within_32bit", original)
    expected_source = (
        "if config.assume_32bit_indexing:\n"
        "if V.graph.sizevars.statically_known_true(e <= int_max):\n"
        "return has_guarding_hint(e) and guarding_hint_or_throw(e) <= int_max\n"
    )
    monkeypatch.setattr(compile_indexing.inspect, "getsource", lambda _: expected_source)
    for version in compile_indexing._VERIFIED_NVIDIA_TORCH_BUILDS:
        monkeypatch.setattr(compile_indexing.torch, "__version__", version)
        assert compile_indexing.supports_avoid_32bit_indexing_guards()

    monkeypatch.setattr(compile_indexing.inspect, "getsource", lambda _: "different helper")
    assert not compile_indexing.supports_avoid_32bit_indexing_guards()

    monkeypatch.setattr(compile_indexing.inspect, "getsource", lambda _: expected_source)
    monkeypatch.setattr(compile_indexing.torch, "__version__", "2.12.0")
    assert not compile_indexing.supports_avoid_32bit_indexing_guards()

    monkeypatch.setattr(compile_indexing.torch, "__version__", "2.15.0a0+different.nv26.11")
    assert not compile_indexing.supports_avoid_32bit_indexing_guards()

    config.avoid_32bit_indexing_guards = False
    assert compile_indexing.supports_avoid_32bit_indexing_guards()

    config.assume_32bit_indexing = True
    assert not compile_indexing.supports_avoid_32bit_indexing_guards()


def test_compile_config_defaults_off() -> None:
    from cosmos_framework.configs.base.defaults.compile import CompileConfig

    config = CompileConfig()
    assert not config.avoid_32bit_indexing_guards
    config.avoid_32bit_indexing_guards = True
    assert config.avoid_32bit_indexing_guards


@pytest.mark.parametrize("entry", ["compatibility", "framework"])
def test_indexing_setting_installed_during_model_construction(monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    class Installed(Exception):
        pass

    def record_install() -> None:
        raise Installed

    monkeypatch.setattr(compile_indexing, "enable_avoid_32bit_indexing_guards", record_install)
    config = SimpleNamespace(compile=SimpleNamespace(enabled=True, avoid_32bit_indexing_guards=True))

    with pytest.raises(Installed):
        if entry == "compatibility":
            from cosmos_framework.compatibility.legacy.models.vlm_model import VLMModel

            VLMModel(config=cast(Any, config), checkpoint=None)
        else:
            from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

            policy = SimpleNamespace(
                use_weighted_ce=False,
                weighted_ce_exponent=1.0,
                normalize_weighted_ce_over_accumulation_window=False,
            )
            config.policy = policy
            ReasonerPipeline(
                config=cast(Any, config), executor_config=cast(Any, SimpleNamespace(policy=policy)), checkpoint=None
            )
