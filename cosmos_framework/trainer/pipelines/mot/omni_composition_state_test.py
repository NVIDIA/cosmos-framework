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

"""CPU unit checks for RF-028 methods with real tiny modules, not construction parity."""

from __future__ import annotations

import ast
import collections
import logging
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch.nn.modules.module import _IncompatibleKeys

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
PIPELINE_PATH = Path(__file__).with_name("pipeline.py")


class TinyCodec(torch.nn.Module):
    scale: torch.nn.Parameter
    calls: list[tuple[str, torch.Tensor, torch.Tensor, bool]]
    is_causal: bool
    audio_channels: int = 2

    def __init__(self, causal: bool = True) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))  # []
        self.calls = []
        self.is_causal = causal

    def encode(self, state: torch.Tensor) -> torch.Tensor:  # [...], returns [...]
        result = state * self.scale  # [...]
        self.calls.append(("encode", state, result, torch.is_grad_enabled()))
        return result

    def decode(self, latent: torch.Tensor) -> torch.Tensor:  # [...], returns [...]
        result = latent / self.scale  # [...]
        self.calls.append(("decode", latent, result, torch.is_grad_enabled()))
        return result

    def get_latent_num_frames(self, pixel_frames: int) -> int:
        return pixel_frames

    def get_pixel_num_frames(self, latent_frames: int) -> int:
        return latent_frames


class FourXCodec(TinyCodec):
    def encode(self, state: torch.Tensor) -> torch.Tensor:  # [B,C,T,H,W], returns [B,C,T_latent,H,W]
        result = state[:, :, ::4] * self.scale  # [B,C,T_latent,H,W]
        self.calls.append(("encode", state, result, torch.is_grad_enabled()))
        return result

    def get_latent_num_frames(self, pixel_frames: int) -> int:
        return (pixel_frames - 1) // 4 + 1

    def get_pixel_num_frames(self, latent_frames: int) -> int:
        return (latent_frames - 1) * 4 + 1


class NoExactInverseCodec(FourXCodec):
    pixel_candidate: int

    def __init__(self, pixel_candidate: int) -> None:
        super().__init__()
        self.pixel_candidate = pixel_candidate

    def get_pixel_num_frames(self, latent_frames: int) -> int:
        return self.pixel_candidate


class WrongPrefixLengthCodec(FourXCodec):
    def encode(self, state: torch.Tensor) -> torch.Tensor:  # [B,C,T,H,W], returns [B,C,1,H,W]
        result = state[:, :, :1] * self.scale  # [B,C,1,H,W]
        self.calls.append(("encode", state, result, torch.is_grad_enabled()))
        return result


class TinyNet(torch.nn.Module):
    language_model: torch.nn.Linear
    head: torch.nn.Linear

    def __init__(self, tied: bool = False) -> None:
        super().__init__()
        self.language_model = torch.nn.Linear(2, 2, bias=False)
        self.head = torch.nn.Linear(2, 2, bias=False)
        if tied:
            self.head.weight = self.language_model.weight  # [2,2]


def source_owner() -> type[torch.nn.Module]:
    """Execute unchanged methods only; full class import is reserved for parity."""
    tree = ast.parse(PIPELINE_PATH.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MoTPipeline")
    methods = {
        "state_dict",
        "load_state_dict",
        "_net_state_dict",
        "_load_net_state_dict",
        "encode",
        "decode",
        "encode_lidar",
        "decode_lidar",
        "encode_sound",
        "decode_sound",
        "_require_lidar_tokenizer",
        "_encode_vision_x0_tokens",
        "_vision_prefix_encode_applicable",
        "_encode_vision_x0_tokens_prefix",
    }
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    predicate = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_is_reasoner_state_dict_key"
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), predicate, cls],
        type_ignores=[],
    )
    scope: dict[str, Any] = {
        "torch": torch,
        "PipelineBase": torch.nn.Module,
        "collections": collections,
        "_IncompatibleKeys": _IncompatibleKeys,
        "log": logging.getLogger(__name__),
    }
    exec(compile(ast.fix_missing_locations(module), str(PIPELINE_PATH), "exec"), scope)
    return scope["MoTPipeline"]


def make_owner(owner_type: type[torch.nn.Module], ema: bool, exclude: bool = False, tied: bool = False) -> Any:
    owner = owner_type.__new__(owner_type)
    torch.nn.Module.__init__(owner)
    owner.config = SimpleNamespace(ema=SimpleNamespace(enabled=ema), exclude_reasoner_weights_from_checkpoint=exclude)
    owner.net = TinyNet(tied)
    if ema:
        owner.net_ema = TinyNet(tied)
    owner.tokenizer_vision_gen = TinyCodec()
    owner.tokenizer_lidar_gen = TinyCodec()
    owner.tokenizer_sound_gen = TinyCodec()
    return owner


def make_prefix_owner(codec: TinyCodec) -> Any:
    owner = make_owner(source_owner(), False)
    owner.tokenizer_vision_gen = codec

    def encode_item(
        self: Any,
        state: torch.Tensor,
        *,
        num_views: int,
    ) -> torch.Tensor:  # state: [B,C,T,H,W], returns [B,C,T_latent,H,W]
        return self.encode(state)  # [B,C,T_latent,H,W]

    owner._encode_vision_item = MethodType(encode_item, owner)
    return owner


@pytest.mark.parametrize("ema", [False, True])
def test_single_owner_literal_names_and_codec_identity(ema: bool) -> None:
    owner = make_owner(source_owner(), ema)
    language_model = owner.net.language_model
    expected_names = ("net.language_model.weight", "net.head.weight")
    if ema:
        expected_names += ("net_ema.language_model.weight", "net_ema.head.weight")
    expected_state = expected_names
    expected_names += ("tokenizer_vision_gen.scale", "tokenizer_lidar_gen.scale", "tokenizer_sound_gen.scale")
    assert tuple(name for name, _ in owner.named_parameters()) == expected_names
    assert tuple(name for name, _ in owner.named_parameters(remove_duplicate=False)) == expected_names
    assert tuple(owner.state_dict()) == expected_state
    assert owner.net.language_model is language_model
    assert [name for name, module in owner.named_modules() if module is language_model] == ["net.language_model"]
    assert len({id(owner.tokenizer_vision_gen), id(owner.tokenizer_lidar_gen), id(owner.tokenizer_sound_gen)}) == 3
    assert tuple(owner.named_buffers()) == ()


@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("exclude", [False, True])
def test_state_round_trip_exclusions_errors_and_destination(ema: bool, exclude: bool) -> None:
    cls = source_owner()
    original = make_owner(cls, ema, exclude)
    restored = make_owner(cls, ema, exclude)
    state = {key: tensor.clone() for key, tensor in original.state_dict().items()}  # values: [2,2]
    expected = ("net.head.weight",) if exclude else ("net.language_model.weight", "net.head.weight")
    if ema:
        expected += ("net_ema.head.weight",) if exclude else ("net_ema.language_model.weight", "net_ema.head.weight")
    assert tuple(state) == expected
    result = restored.load_state_dict(state, strict=False)
    assert result == _IncompatibleKeys([], [])
    assert tuple(restored.state_dict()) == expected
    for key, value in restored.state_dict().items():
        assert torch.equal(value, state[key])
    destination: dict[str, torch.Tensor] = {}
    assert original.state_dict(destination=destination, prefix="composition.") is destination
    assert tuple(destination) == tuple("composition." + key for key in expected)
    with pytest.raises(ValueError, match="Strict mode is not supported"):
        restored.load_state_dict(state)
    with pytest.raises(ValueError, match="Assign mode is not supported"):
        restored.load_state_dict(state, strict=False, assign=True)
    incomplete = dict(state)
    del incomplete["net.head.weight"]
    incomplete["foreign"] = torch.ones(1)  # [1]
    incomplete["net.extra"] = torch.ones(1)  # [1]
    result = restored.load_state_dict(incomplete, strict=False)
    assert result.missing_keys == ["net.head.weight"]
    assert result.unexpected_keys == ["foreign", "net.extra"]


def test_tied_parameters_and_buffers_keep_their_registered_paths() -> None:
    owner = make_owner(source_owner(), False, tied=True)
    owner.net.register_buffer("version", torch.tensor(7))  # []
    assert owner.net.head.weight is owner.net.language_model.weight
    assert tuple(name for name, _ in owner.named_parameters()) == (
        "net.language_model.weight",
        "tokenizer_vision_gen.scale",
        "tokenizer_lidar_gen.scale",
        "tokenizer_sound_gen.scale",
    )
    assert tuple(name for name, _ in owner.named_parameters(remove_duplicate=False)) == (
        "net.language_model.weight",
        "net.head.weight",
        "tokenizer_vision_gen.scale",
        "tokenizer_lidar_gen.scale",
        "tokenizer_sound_gen.scale",
    )
    assert tuple(name for name, _ in owner.named_buffers()) == ("net.version",)
    assert tuple(owner.state_dict()) == ("net.version", "net.language_model.weight", "net.head.weight")


@pytest.mark.parametrize(
    "method,codec_attr",
    [
        ("encode", "tokenizer_vision_gen"),
        ("decode", "tokenizer_vision_gen"),
        ("encode_lidar", "tokenizer_lidar_gen"),
        ("decode_lidar", "tokenizer_lidar_gen"),
        ("encode_sound", "tokenizer_sound_gen"),
        ("decode_sound", "tokenizer_sound_gen"),
    ],
)
def test_codec_wrappers_reach_the_registered_object(method: str, codec_attr: str) -> None:
    owner = make_owner(source_owner(), False)
    codec = getattr(owner, codec_attr)
    state = torch.arange(6.0).reshape(2, 3)  # [C,T]
    result = getattr(owner, method)(state)  # [C,T]
    assert len(codec.calls) == 1
    operation, received, produced, grad_enabled = codec.calls[0]
    assert operation == method.split("_")[0]
    assert not grad_enabled
    if codec_attr == "tokenizer_sound_gen":
        assert received.shape == (1, 2, 3)
        assert received.data_ptr() == state.data_ptr()
        assert result.data_ptr() == produced.data_ptr()
    else:
        assert received is state
        assert result is produced
    assert getattr(owner, codec_attr) is codec


def test_absent_optional_codecs_retain_errors() -> None:
    owner = make_owner(source_owner(), False)
    owner.tokenizer_lidar_gen = None
    owner.tokenizer_sound_gen = None
    state = torch.ones(2, 3)  # [C,T]
    with pytest.raises(ValueError, match="[Ll]iDAR"):
        owner.encode_lidar(state)
    for method in (owner.encode_sound, owner.decode_sound):
        with pytest.raises(AssertionError, match="Sound tokenizer not initialized"):
            method(state)


@pytest.mark.parametrize(
    "scenario", ["training", "prefix", "noncausal", "multiitem", "multiview", "mismatch", "empty", "full"]
)
def test_prefix_encode_exact_fallback_and_values(scenario: str) -> None:
    owner = make_owner(source_owner(), False)
    owner.tokenizer_vision_gen.is_causal = scenario != "noncausal"
    codec = owner.tokenizer_vision_gen

    def encode_item(self: Any, state: torch.Tensor, *, num_views: int) -> torch.Tensor:
        return self.encode(state)  # [B,C,T,H,W]

    owner._encode_vision_item = MethodType(encode_item, owner)
    state = torch.arange(1.0, 6.0).reshape(1, 1, 5, 1, 1)  # [B,C,T,H,W]
    indexes = None if scenario == "training" else [[0]]
    if scenario == "mismatch":
        indexes = [[0], [0]]
    elif scenario == "empty":
        indexes = [[]]
    elif scenario == "full":
        indexes = [[4]]
    kwargs = {"num_views_per_vision_item": [2]} if scenario == "multiview" else {}
    with torch.no_grad():
        result = owner._encode_vision_x0_tokens([state], [1] if scenario == "multiitem" else None, indexes, **kwargs)[
            0
        ]  # [B,C,T,H,W]
    assert len(codec.calls) == 1
    assert codec.calls[0][1].shape[2] == (1 if scenario == "prefix" else 5)
    expected = state * 2  # [B,C,T,H,W]
    if scenario == "prefix":
        expected[:, :, 1:] = 0  # [B,C,T_tail,H,W]
    assert torch.equal(result, expected)


def test_prefix_encode_rejects_grad_enabled_before_calling_codec() -> None:
    owner = make_owner(source_owner(), False)
    state = torch.ones(1, 1, 5, 1, 1)  # [B,C,T,H,W]
    with torch.enable_grad(), pytest.raises(ValueError, match="prefix-encode optimization is inference-only"):
        owner._encode_vision_x0_tokens([state], None, [[0]])
    assert owner.tokenizer_vision_gen.calls == []


def test_prefix_encode_uses_exact_four_x_temporal_prefix() -> None:
    codec = FourXCodec()
    owner = make_prefix_owner(codec)
    state = torch.arange(1.0, 10.0).reshape(1, 1, 9, 1, 1)  # [B,C,T,H,W]

    with torch.no_grad():
        result = owner._encode_vision_x0_tokens([state], None, [[1]])[0]  # [B,C,T_latent,H,W]

    assert len(codec.calls) == 1
    assert codec.calls[0][1].shape[2] == 5
    expected = state[:, :, ::4] * 2  # [B,C,T_latent,H,W]
    expected[:, :, 2:] = 0  # [B,C,T_generated,H,W]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("pixel_candidate", [0, 4])
def test_prefix_encode_falls_back_when_pixel_inverse_is_not_exact(pixel_candidate: int) -> None:
    codec = NoExactInverseCodec(pixel_candidate)
    owner = make_prefix_owner(codec)
    state = torch.arange(1.0, 10.0).reshape(1, 1, 9, 1, 1)  # [B,C,T,H,W]

    with torch.no_grad():
        result = owner._encode_vision_x0_tokens([state], None, [[1]])[0]  # [B,C,T_latent,H,W]

    assert len(codec.calls) == 1
    assert codec.calls[0][1].shape[2] == 9
    torch.testing.assert_close(result, state[:, :, ::4] * 2, rtol=0, atol=0)


def test_prefix_encode_rejects_incorrect_encoded_prefix_length() -> None:
    codec = WrongPrefixLengthCodec()
    owner = make_prefix_owner(codec)
    state = torch.arange(1.0, 10.0).reshape(1, 1, 9, 1, 1)  # [B,C,T,H,W]

    with torch.no_grad(), pytest.raises(AssertionError, match="produced 1 latent frames, expected 2"):
        owner._encode_vision_x0_tokens([state], None, [[1]])
    assert len(codec.calls) == 1
    assert codec.calls[0][1].shape[2] == 5
