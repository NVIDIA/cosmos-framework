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

"""Exact raw-class dispatch checks, not model numerical parity."""

from importlib.util import find_spec
from typing import Any

import pytest
from torch import nn

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_registration_preserves_identity_and_rejects_replacement() -> None:
    assert find_spec("cosmos_framework.runtime.registry") is not None
    from cosmos_framework.runtime.registry import get_model_manifest, register_model_family

    class Model(nn.Module):
        pass

    manifest = {"model_class": Model}
    register_model_family(manifest)
    register_model_family(manifest)
    assert get_model_manifest(Model) is manifest
    with pytest.raises(ValueError):
        register_model_family({"model_class": Model})
    assert get_model_manifest(Model) is manifest


def test_lookup_does_not_guess_unregistered_classes_or_subclasses() -> None:
    from cosmos_framework.runtime.registry import get_model_manifest, register_model_family

    class Model(nn.Module):
        pass

    class Derived(Model):
        pass

    with pytest.raises(KeyError):
        get_model_manifest(Model)
    register_model_family({"model_class": Model})
    with pytest.raises(KeyError):
        get_model_manifest(Derived)


@pytest.mark.parametrize("family_index", [0, 1])
def test_parallel_entry_dispatches_raw_class_and_returns_wrapper(family_index: int) -> None:
    from cosmos_framework.runtime.assembly import parallelize_model
    from cosmos_framework.runtime.registry import get_model_manifest, register_model_family

    class First(nn.Module):
        pass

    class Second(nn.Module):
        pass

    first_result, second_result = nn.Identity(), nn.Identity()
    calls: list[tuple[int, nn.Module, dict[str, Any]]] = []

    def first_policy(model: nn.Module, **kwargs: Any) -> nn.Module:
        calls.append((0, model, kwargs))
        return first_result

    def second_policy(model: nn.Module, **kwargs: Any) -> nn.Module:
        calls.append((1, model, kwargs))
        return second_result

    register_model_family({"model_class": First, "parallelize": first_policy})
    register_model_family({"model_class": Second, "parallelize": second_policy})
    model = (First, Second)[family_index]()
    dims, compile_config, ac_config, mp_policy = object(), object(), object(), object()
    result = parallelize_model(model, dims, compile_config, ac_config, "replicated", mp_policy)
    assert result is (first_result, second_result)[family_index]
    assert len(calls) == 1
    selected, original, forwarded = calls[0]
    assert selected == family_index
    assert original is model
    assert forwarded == {
        "parallel_dims": dims,
        "compile_config": compile_config,
        "ac_config": ac_config,
        "attention_io_layout": "replicated",
        "mp_policy": mp_policy,
    }
    with pytest.raises(KeyError):
        get_model_manifest(type(result))
    assert model.state_dict() == {}
    assert not any(
        hasattr(model, name) for name in ("build_packed_sequence", "sequence_execution", "generate_reasoner_text")
    )


def test_generic_construction_does_not_consume_nested_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.runtime import assembly

    class Model(nn.Module):
        pass

    config = {"vlm_config": {"model_instance": {"_target_": "unavailable.nested.Factory"}}}
    constructed = Model()
    seen: list[object] = []

    def build_model(original: Any) -> nn.Module:
        seen.append(original)
        return constructed

    manifest = {"model_class": Model, "build_model": build_model}

    def locate(target: str) -> dict[str, Any]:
        assert target == "test.family.MANIFEST"
        return manifest

    monkeypatch.setattr(assembly, "locate", locate)
    assert assembly.build_from_manifest(config, "test.family.MANIFEST") is constructed
    assert len(seen) == 1 and seen[0] is config
    assert config["vlm_config"]["model_instance"]["_target_"] == "unavailable.nested.Factory"
    assert constructed.state_dict() == {}
    assert not hasattr(constructed, "sequence_execution")
