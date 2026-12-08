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

"""Sequence ownership and native-model bindings for the common CP entry point."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.reasoner import parallelize as parallelize_vlm
from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.parallelism.vlm_context_parallel import (
    ContextParallelBatchPolicy,
    prepare_context_parallel_batch,
    shard_decoder_inputs,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("position_axes", [None, 3])
@pytest.mark.parametrize("mode", ["text", "media", "decoder"])
def test_global_targets_and_tokens_have_one_owner(position_axes: int | None, mode: str) -> None:
    ids = torch.arange(16).reshape(1, 16)
    labels = ids.clone()
    labels[:, :9] = -100  # Includes complete empty-target shards.
    labels[:, 14:] = -100
    positions = ids if position_axes is None else ids.unsqueeze(0).expand(position_axes, -1, -1)
    boundaries = torch.tensor([0, 7, 14, 16], dtype=torch.int32)
    mask = (ids < 14).long()
    pixels = torch.ones(1, 3)
    batch: dict[str, Any] = dict(
        input_ids=ids,
        labels=labels,
        position_ids=positions,
        attention_mask=mask,
        cu_seq_lens_q=boundaries,
        cu_seq_lens_k=boundaries,
        context_parallel_size=4,
    )
    if mode == "media":
        batch["pixel_values"] = pixels
    policy = ContextParallelBatchPolicy(
        position_axes=position_axes,
        allow_multimodal=mode == "media",
        keep_full_inputs=mode == "decoder",
        requires_packed=mode == "decoder",
    )
    targets = torch.cat([labels[:, 1:], labels.new_full((1, 1), -100)], dim=-1)
    for rank in range(4):
        with (
            patch("torch.distributed.get_world_size", return_value=4),
            patch("torch.distributed.get_rank", return_value=rank),
        ):
            local = prepare_context_parallel_batch(batch, MagicMock(), policy=policy)
            section = slice(rank * 4, (rank + 1) * 4)
            assert torch.equal(local["labels"], targets[:, section])
            assert local["cu_seq_lens_q"] is boundaries and local["cu_seq_lens_k"] is boundaries
            if mode == "text":
                assert torch.equal(local["input_ids"], ids[:, section])
                assert torch.equal(local["position_ids"], positions[..., section])
                assert "context_parallel_token_mask" not in local
            else:
                assert local["input_ids"] is ids and local["position_ids"] is positions
                assert torch.equal(local["context_parallel_token_mask"], mask[:, section])
                if mode == "media":
                    assert local["pixel_values"] is pixels
                hidden = ids.unsqueeze(-1).float().requires_grad_()
                result = shard_decoder_inputs(
                    dict(
                        inputs_embeds=hidden,
                        position_ids=positions,
                        attention_mask=mask,
                        padding_mask=mask,
                        packing_args=boundaries,
                    ),
                    MagicMock(),
                    position_axes=position_axes,
                    clone_embeddings=mode == "media",
                )
                assert result["packing_args"] is boundaries
                assert torch.equal(result["inputs_embeds"], hidden[:, section])
                assert torch.equal(result["position_ids"], positions[..., section])
                assert torch.equal(result["padding_mask"], mask[:, section])
                result["inputs_embeds"].sum().backward()
                expected = torch.zeros_like(hidden)
                expected[:, section] = 1
                assert hidden.grad is not None
                assert torch.equal(hidden.grad, expected)
    assert torch.equal(batch["labels"], labels) and batch["input_ids"] is ids


class _Decoder(nn.Module):
    layers: nn.ModuleList

    def __init__(self) -> None:
        super().__init__()
        layer = nn.Module()
        layer.self_attn = nn.Linear(2, 2, bias=False)
        self.layers = nn.ModuleList([layer])

    def forward(self, **kwargs: Any) -> dict[str, Any]:
        return kwargs


class _NativeRoot(nn.Module):
    config: SimpleNamespace
    _cosmos_fused_weighted_ce: bool


def _native_wrapper() -> HFModel:
    """Exercise HFModel's Qwen bindings without loading pretrained weights."""
    config = SimpleNamespace(
        model_type="qwen3_vl",
        text_config=SimpleNamespace(
            rope_scaling=None,
            _attn_implementation="cosmos",
            num_attention_heads=16,
            num_key_value_heads=8,
            attention_dropout=0.0,
        ),
    )
    native = _NativeRoot()
    native.config = config
    native._cosmos_fused_weighted_ce = True
    native.model = nn.Module()
    native.model.language_model = _Decoder()
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.sound_und = False
    wrapper.model, wrapper.hf_config = native, config
    wrapper.context_parallel_batch_policy = None
    return wrapper


@pytest.mark.parametrize("audio,at_decoder", [(False, False), (False, True), (True, True)])
def test_cp_binding_preserves_checkpoint_keys_and_shards_only_at_selected_stage(audio: bool, at_decoder: bool) -> None:
    wrapper = _native_wrapper()
    wrapper.sound_und = audio
    original = {key: value.clone() for key, value in wrapper.state_dict().items()}
    spec = wrapper.context_parallel_spec()
    if audio:
        assert spec.keep_full_inputs is True
        assert spec.fusion_module is None
    if at_decoder and not audio:
        spec = replace(spec, keep_full_inputs=True, requires_packed=True, decoder_packing_key="packing_args")
    group = MagicMock()
    with (
        patch.object(wrapper, "context_parallel_spec", return_value=spec),
        patch("torch.distributed.get_world_size", return_value=4),
        patch("torch.distributed.get_rank", return_value=1),
    ):
        parallelize_vlm.apply_cp(wrapper, group, allow_multimodal=True)
        assert getattr(wrapper.model, "_cosmos_cp_group") is group
        assert all(getattr(module, "_cosmos_cp_group") is group for module in spec.attention_modules)
        policy = wrapper.context_parallel_batch_policy
        assert isinstance(policy, ContextParallelBatchPolicy)
        assert policy.keep_full_inputs is at_decoder
        assert len(spec.decoder._forward_pre_hooks) == int(at_decoder)
        hidden = torch.arange(32).reshape(1, 16, 2).float().requires_grad_()
        positions = torch.arange(16).reshape(1, 1, 16).expand(3, 1, 16)
        boundaries = torch.tensor([0, 7, 16], dtype=torch.int32)
        result = spec.decoder(inputs_embeds=hidden, position_ids=positions, packing_args=boundaries)
        expected = hidden[:, 4:8] if at_decoder else hidden
        assert torch.equal(result["inputs_embeds"], expected)
        assert result["packing_args"] is boundaries
        with pytest.raises(ValueError, match="already configured"):
            parallelize_vlm.apply_cp(wrapper, group)
    current = wrapper.state_dict()
    assert current.keys() == original.keys()
    assert all(torch.equal(current[key], value) for key, value in original.items())


def test_cp_compile_binding_installs_traceable_mesh_on_attention() -> None:
    wrapper = _native_wrapper()
    spec = wrapper.context_parallel_spec()
    group = MagicMock()
    mesh = MagicMock()
    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        parallelize_vlm.apply_cp(wrapper, group, compile_cp_mesh=mesh)
    assert all(getattr(module, "_cosmos_cp_mesh") is mesh for module in spec.attention_modules)


@pytest.mark.parametrize(
    ("fused_ce_enabled", "external_objective", "error"),
    [
        (True, False, None),
        (False, True, None),
        (False, False, "requires fused weighted CE or a caller-declared external objective"),
        (True, True, "cannot combine fused weighted CE with an external objective"),
    ],
)
def test_cp_requires_exactly_one_declared_objective(
    fused_ce_enabled: bool, external_objective: bool, error: str | None
) -> None:
    wrapper = _native_wrapper()
    # The native Qwen binding trains through the fused CE and declares no external objective.
    assert wrapper.context_parallel_spec().external_objective is False
    spec = replace(
        wrapper.context_parallel_spec(), fused_ce_enabled=fused_ce_enabled, external_objective=external_objective
    )
    group = MagicMock()
    with (
        patch.object(wrapper, "context_parallel_spec", return_value=spec),
        patch("torch.distributed.get_world_size", return_value=4),
    ):
        if error is None:
            parallelize_vlm.apply_cp(wrapper, group)
            assert all(getattr(module, "_cosmos_cp_group") is group for module in spec.attention_modules)
        else:
            with pytest.raises(ValueError, match=error):
                parallelize_vlm.apply_cp(wrapper, group)
            assert getattr(wrapper.model, "_cosmos_cp_group", None) is None
            assert wrapper.context_parallel_batch_policy is None


@pytest.mark.parametrize("cp_enabled", [False, True])
def test_cp_precedes_wrapping_and_cp1_does_not_configure_cp(cp_enabled: bool) -> None:
    order: list[str] = []
    dims = MagicMock(cp_enabled=cp_enabled)
    with (
        patch.object(parallelize_vlm, "apply_cp", side_effect=lambda *args, **kwargs: order.append("cp")),
        patch.object(parallelize_vlm, "apply_ac", side_effect=lambda *args, **kwargs: order.append("ac") or []),
        patch.object(
            parallelize_vlm, "apply_compile", side_effect=lambda *args, **kwargs: order.append("compile") or []
        ),
        patch.object(parallelize_vlm, "apply_fsdp", side_effect=lambda *args, **kwargs: order.append("fsdp")),
    ):
        parallelize_vlm.parallelize(
            _native_wrapper(),
            dims,
            ParallelismConfig(),
            "bfloat16",
            ActivationCheckpointingConfig(),
        )
    assert order == (["cp"] if cp_enabled else []) + ["ac", "compile", "fsdp"]
    if not cp_enabled:
        dims.cp_mesh.get_group.assert_not_called()


def test_multimodal_flag_and_native_model_eligibility_are_explicit() -> None:
    wrapper = _native_wrapper()
    wrapper.hf_config.model_type = "unsupported"
    with pytest.raises(NotImplementedError, match="no validated"):
        wrapper.context_parallel_spec()
    ids = torch.arange(8).reshape(1, 8)
    data = dict(
        input_ids=ids,
        labels=ids,
        attention_mask=torch.ones_like(ids),
        pixel_values=torch.ones(1, 3),
        context_parallel_size=4,
    )
    with patch("torch.distributed.get_world_size", return_value=4):
        with pytest.raises(NotImplementedError, match="without media"):
            prepare_context_parallel_batch(data, MagicMock(), policy=ContextParallelBatchPolicy(position_axes=3))
