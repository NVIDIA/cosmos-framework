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

"""Tests for pure-model boundary contracts."""

import inspect
from typing import Any, Protocol, get_type_hints

import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh

from cosmos_framework.contracts import model as model_contracts
from cosmos_framework.contracts.state import ReasonerKVCachePort

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_mot_reasoner_ports_have_exact_independent_call_shapes() -> None:
    assert not hasattr(model_contracts, "ReasonerPort")

    teacher_port = model_contracts.MoTTeacherForcedReasonerPort
    teacher = teacher_port.teacher_forced_forward
    teacher_signature = inspect.signature(teacher)
    assert list(teacher_signature.parameters) == [
        "self",
        "pack",
        "attention_mask",
        "position_ids",
        "natten_metadata_list",
        "memory",
    ]
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in teacher_signature.parameters.values()
    )
    assert teacher_signature.parameters["pack"].default is inspect.Parameter.empty
    assert teacher_signature.parameters["attention_mask"].default is inspect.Parameter.empty
    assert teacher_signature.parameters["position_ids"].default is inspect.Parameter.empty
    assert teacher_signature.parameters["natten_metadata_list"].default is None
    assert teacher_signature.parameters["memory"].default is None
    assert get_type_hints(teacher) == {
        "pack": Any,
        "attention_mask": Any,
        "position_ids": torch.Tensor,
        "natten_metadata_list": list[Any] | None,
        "memory": Any | None,
        "return": tuple[Any, dict[str, model_contracts.LBLMetadataPort]],
    }

    cached_port = model_contracts.MoTCachedReasonerPort
    cached = cached_port.cached_hidden_state_forward
    cached_signature = inspect.signature(cached)
    assert list(cached_signature.parameters) == [
        "self",
        "input_ids",
        "cache",
        "position_ids",
        "inputs_embeds",
        "visual_pos_masks",
        "deepstack_visual_embeds",
    ]
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in cached_signature.parameters.values()
    )
    assert cached_signature.parameters["input_ids"].default is inspect.Parameter.empty
    assert cached_signature.parameters["cache"].default is inspect.Parameter.empty
    for name in ("position_ids", "inputs_embeds", "visual_pos_masks", "deepstack_visual_embeds"):
        assert cached_signature.parameters[name].default is None
    namespace = {**vars(model_contracts), "ReasonerKVCachePort": ReasonerKVCachePort}
    assert get_type_hints(cached, globalns=namespace) == {
        "input_ids": torch.Tensor | None,
        "cache": ReasonerKVCachePort | None,
        "position_ids": torch.Tensor | None,
        "inputs_embeds": torch.Tensor | None,
        "visual_pos_masks": torch.Tensor | None,
        "deepstack_visual_embeds": list[torch.Tensor] | None,
        "return": torch.Tensor,
    }

    for port in (teacher_port, cached_port):
        assert Protocol in port.__bases__
        assert not issubclass(port, torch.nn.Module)
        with pytest.raises(TypeError, match="Protocols cannot be instantiated"):
            port()


def test_lbl_metadata_is_a_read_only_view_used_by_model_outputs() -> None:
    """Model outputs expose the seven anchored router-statistics fields without Any."""
    lbl_metadata_port = model_contracts.LBLMetadataPort

    required_fields = {
        "num_tokens_per_expert": torch.Tensor,
        "num_tokens": torch.Tensor,
        "mean_router_prob_per_expert": torch.Tensor,
        "top_k": torch.Tensor,
        "sample_num_tokens_per_expert": torch.Tensor | None,
        "sample_num_tokens": torch.Tensor | None,
        "sample_router_prob_sum_per_expert": torch.Tensor | None,
    }
    for field_name, expected_type in required_fields.items():
        descriptor: object = vars(lbl_metadata_port)[field_name]
        assert isinstance(descriptor, property)
        assert descriptor.fget is not None
        assert get_type_hints(descriptor.fget)["return"] == expected_type

    output_hints = get_type_hints(model_contracts.ModelOutputs)
    assert output_hints["lbl_metadata_und"] is lbl_metadata_port
    assert output_hints["lbl_metadata_gen"] is lbl_metadata_port


def test_sequence_execution_preserves_pack_type_across_bound_calls() -> None:
    """Sequence execution accepts and returns one unchanged generic pack type."""
    execution_port = model_contracts.SequenceExecutionPort

    shard_descriptor: object = vars(execution_port)["sequence_shard_size"]
    assert isinstance(shard_descriptor, property)
    assert shard_descriptor.fget is not None
    assert get_type_hints(shard_descriptor.fget)["return"] is int

    prepare_signature = inspect.signature(execution_port.prepare)
    assert list(prepare_signature.parameters) == ["self", "input_pack", "position_ids"]
    prepare_hints = get_type_hints(execution_port.prepare)
    pack_type = prepare_hints["input_pack"]
    assert prepare_hints["position_ids"] is torch.Tensor
    # RF-056 sync 4 (main a835c1bc4a7; RR-01 option A): prepare binds ContextParallelInput.from_packed and returns
    # its ownership plan over the same pack type; localize binds ContextParallelOutput.from_packed.
    assert prepare_hints["return"] == model_contracts.ContextParallelInputPort[pack_type]

    localize_signature = inspect.signature(execution_port.localize)
    assert list(localize_signature.parameters) == ["self", "packed_outputs"]
    assert get_type_hints(execution_port.localize) == {
        "packed_outputs": pack_type,
        "return": model_contracts.ContextParallelOutputPort,
    }

    restore_signature = inspect.signature(execution_port.restore)
    # Main a835c1bc4a7 removed the correct_cp_gradients and bounded_memory options of the bound restore call.
    assert list(restore_signature.parameters) == ["self", "packed_outputs"]
    assert get_type_hints(execution_port.restore) == {"packed_outputs": pack_type, "return": torch.Tensor}


def test_context_parallel_ownership_ports_are_read_only_type_views() -> None:
    """RF-056 sync 4 (RR-01 option A): the four type-only views of main a835c1bc4a7's CP ownership classes."""
    expected_fields = {
        model_contracts.LocalInputShardPort: {
            "source_rows": torch.Tensor,
            "local_rows": torch.Tensor,
            "valid_mask": torch.Tensor | None,
            "is_identity": bool,
        },
        model_contracts.LocalPredictionShardPort: {
            "hidden_states": torch.Tensor,
            "prediction_indices": torch.Tensor,
            "local_rows": torch.Tensor,
            "gather_rows": torch.Tensor,
            "local_length": int,
            "cp_mesh": DeviceMesh,
        },
        model_contracts.ContextParallelInputPort: {"position_ids": torch.Tensor, "local_length": int},
        model_contracts.ContextParallelOutputPort: {"hidden_states": torch.Tensor},
    }
    expected_methods = {
        model_contracts.LocalInputShardPort: {"write"},
        model_contracts.LocalPredictionShardPort: {"gather"},
        model_contracts.ContextParallelInputPort: {"select", "pack"},
        model_contracts.ContextParallelOutputPort: {"select"},
    }
    for port, fields in expected_fields.items():
        assert Protocol in port.__bases__ or any(
            getattr(base, "__origin__", None) is Protocol for base in port.__orig_bases__
        )
        public = {name for name in vars(port) if not name.startswith("_")}
        assert public == set(fields) | expected_methods[port], port
        for field_name, expected_type in fields.items():
            descriptor: object = vars(port)[field_name]
            assert isinstance(descriptor, property)
            assert descriptor.fset is None and descriptor.fdel is None
            assert get_type_hints(descriptor.fget) == {"return": expected_type}
        with pytest.raises(TypeError, match="Protocols cannot be instantiated"):
            port()
    assert get_type_hints(model_contracts.LocalInputShardPort.write) == {
        "buffer": torch.Tensor,
        "values": torch.Tensor,
        "return": type(None),
    }
    assert get_type_hints(model_contracts.LocalPredictionShardPort.gather) == {
        "predictions": torch.Tensor,
        "return": torch.Tensor,
    }
    input_port = model_contracts.ContextParallelInputPort
    assert get_type_hints(input_port.select) == {
        "global_indices": torch.Tensor,
        "return": model_contracts.LocalInputShardPort,
    }
    pack_hints = get_type_hints(input_port.pack)
    assert list(pack_hints) == ["hidden_states", "return"] and pack_hints["hidden_states"] is torch.Tensor
    assert get_type_hints(model_contracts.ContextParallelOutputPort.select) == {
        "global_indices": torch.Tensor,
        "input_shard": model_contracts.LocalInputShardPort | None,
        "return": model_contracts.LocalPredictionShardPort,
    }


def test_replicated_projection_preserves_bound_tensor_call() -> None:
    projection_port = model_contracts.ReplicatedAttentionIOProjectionPort
    signature = inspect.signature(projection_port.__call__)
    assert list(signature.parameters) == ["self", "local_und_attn", "local_gen_attn"]
    assert all(parameter.default is inspect.Parameter.empty for parameter in signature.parameters.values())
    assert get_type_hints(projection_port.__call__) == {
        "local_und_attn": torch.Tensor,
        "local_gen_attn": torch.Tensor,
        "return": tuple[torch.Tensor, torch.Tensor],
    }


def test_replicated_projection_model_view_has_only_six_read_only_fields() -> None:
    model_view = model_contracts.ReplicatedAttentionIOProjectionModelView
    expected_fields = {
        "hidden_size": int,
        "num_attention_heads": int,
        "num_key_value_heads": int,
        "head_dim": int,
        "o_proj_moe_gen": torch.nn.Linear,
        "replicated_attention_io_cp_mesh": DeviceMesh | None,
    }
    actual_fields = {name for name in vars(model_view) if not name.startswith("_")}
    assert actual_fields == set(expected_fields)
    for field_name, expected_type in expected_fields.items():
        descriptor: object = vars(model_view)[field_name]
        assert isinstance(descriptor, property)
        assert descriptor.fget is not None
        assert descriptor.fset is None
        assert descriptor.fdel is None
        assert list(inspect.signature(descriptor.fget).parameters) == ["self"]
        assert get_type_hints(descriptor.fget) == {"return": expected_type}


def test_replicated_projection_ports_are_type_only_not_model_bases() -> None:
    for port in (
        model_contracts.ReplicatedAttentionIOProjectionPort,
        model_contracts.ReplicatedAttentionIOProjectionModelView,
    ):
        assert Protocol in port.__bases__
        assert not issubclass(port, torch.nn.Module)
        with pytest.raises(TypeError, match="Protocols cannot be instantiated"):
            port()


def test_sequence_pack_ops_match_anchored_callable_view() -> None:
    """Injected pack operations retain the pinned runtime helper call shapes."""
    ops_port = model_contracts.SequencePackOpsPort

    expected_parameters = {
        "from_mode_splits": ["self", "causal_seq", "full_only_seq", "orig", "is_sharded"],
        "from_und_gen_splits": ["self", "und_seq", "gen_seq", "orig"],
        "get_all_seq_unpadded": ["self", "pack"],
        "get_und_seq": ["self", "pack"],
        "get_gen_seq": ["self", "pack"],
        "get_causal_seq": ["self", "pack"],
        "get_full_only_seq": ["self", "pack"],
        "get_und_position_ids": ["self", "position_ids", "meta"],
        "get_gen_position_ids": ["self", "position_ids", "meta"],
        # RF-056 sync 4 (main a835c1bc4a7; RR-01 option A): the stream position-ID padding of context_parallel_inputs.
        "_pad_to_size": ["self", "size", "x", "pad_value"],
    }
    for method_name, parameter_names in expected_parameters.items():
        assert list(inspect.signature(getattr(ops_port, method_name)).parameters) == parameter_names

    from_mode_splits_signature = inspect.signature(ops_port.from_mode_splits)
    assert from_mode_splits_signature.parameters["is_sharded"].default is None

    from_mode_splits_hints = get_type_hints(ops_port.from_mode_splits)
    pack_type = from_mode_splits_hints["orig"]
    assert from_mode_splits_hints == {
        "causal_seq": torch.Tensor,
        "full_only_seq": torch.Tensor,
        "orig": pack_type,
        "is_sharded": bool | None,
        "return": pack_type,
    }
    assert get_type_hints(ops_port.from_und_gen_splits) == {
        "und_seq": torch.Tensor,
        "gen_seq": torch.Tensor,
        "orig": pack_type,
        "return": pack_type,
    }
    for method_name in ("get_all_seq_unpadded", "get_und_seq", "get_gen_seq"):
        hints = get_type_hints(getattr(ops_port, method_name))
        assert hints == {"pack": pack_type, "return": torch.Tensor}
    for method_name in ("get_causal_seq", "get_full_only_seq"):
        hints = get_type_hints(getattr(ops_port, method_name))
        assert hints == {"pack": pack_type, "return": tuple[torch.Tensor, torch.Tensor]}
    for method_name in ("get_und_position_ids", "get_gen_position_ids"):
        hints = get_type_hints(getattr(ops_port, method_name))
        assert hints == {"position_ids": torch.Tensor, "meta": pack_type, "return": torch.Tensor}
    assert inspect.signature(ops_port._pad_to_size).parameters["pad_value"].default == 0
    assert get_type_hints(ops_port._pad_to_size) == {
        "size": int,
        "x": torch.Tensor,
        "pad_value": int | float,
        "return": torch.Tensor,
    }
