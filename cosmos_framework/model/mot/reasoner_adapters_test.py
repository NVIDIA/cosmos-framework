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

"""Real three-family component checks for the non-owning MoT Reasoner views."""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import pytest
import torch

from cosmos_framework.model.mot.adapters import (
    MoTCachedReasonerAdapter,
    MoTTeacherForcedReasonerAdapter,
)


# Helpers formerly imported from the retired legacy comparison model/mot/mot_wrapper_parity_test.py.
def _modules() -> tuple[Any, dict[str, type[torch.nn.Module]]]:
    unified = importlib.import_module("cosmos_framework.model.mot.unified_mot")
    classes = {
        "dense": importlib.import_module("cosmos_framework.model.mot.qwen3_vl").Qwen3VLTextForCausalLM,
        "moe": importlib.import_module(
            "cosmos_framework.model.mot.qwen3_vl_moe"
        ).Qwen3VLMoeTextForCausalLM,
        "nemotron": importlib.import_module(
            "cosmos_framework.model.mot.nemotron"
        ).Nemotron3DenseVLTextForCausalLM,
    }
    return unified, classes


def _text_config() -> dict[str, Any]:
    return {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "attention_bias": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
    }


def _config(unified: Any, family: str, *, include_gen_pathway: bool, include_visual: bool = False) -> Any:
    text = _text_config()
    if family == "dense":
        config_dict: dict[str, Any] = {
            "text_config": text,
            "tie_word_embeddings": True,
        }
        if include_visual:
            config_dict["vision_config"] = {
                "depth": 1,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_heads": 2,
                "in_channels": 3,
                "patch_size": 1,
                "spatial_merge_size": 1,
                "temporal_patch_size": 1,
                "out_hidden_size": 16,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [],
            }
        return unified.Qwen3VLMoTConfig(
            config_dict,
            include_gen_pathway=include_gen_pathway,
            include_visual=include_visual,
        )
    if family == "moe":
        return unified.Qwen3VLMoeMoTConfig(
            {
                "text_config": {
                    **text,
                    "moe_intermediate_size": 8,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 0]},
                },
                "tie_word_embeddings": True,
            },
            include_gen_pathway=include_gen_pathway,
        )
    nemotron = {**text, "num_hidden_layers": 2, "mlp_bias": True, "tie_word_embeddings": True}
    del nemotron["rms_norm_eps"]
    return unified.Nemotron3DenseVLMoTConfig(
        nemotron,
        include_gen_pathway=include_gen_pathway,
    )


def _gpu_config(unified: Any, family: str) -> Any:
    text = {
        "vocab_size": 64,
        "hidden_size": 512,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "attention_bias": True,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
    }
    if family == "dense":
        return unified.Qwen3VLMoTConfig(
            {"text_config": {**text, "rms_norm_eps": 1e-6}, "tie_word_embeddings": True},
            include_gen_pathway=True,
            include_visual=False,
        )
    if family == "moe":
        return unified.Qwen3VLMoeMoTConfig(
            {
                "text_config": {
                    **text,
                    "rms_norm_eps": 1e-6,
                    "moe_intermediate_size": 8,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "rope_scaling": {"rope_type": "default", "mrope_section": [12, 10, 10]},
                },
                "tie_word_embeddings": True,
            },
            include_gen_pathway=True,
            include_visual=False,
        )
    return unified.Nemotron3DenseVLMoTConfig(
        {**text, "mlp_bias": True, "tie_word_embeddings": True},
        qk_norm_for_text=False,
        include_gen_pathway=True,
        include_visual=False,
    )


def _metadata(metadata: Any) -> Any:
    if metadata is None:
        return None
    return {
        field: None if value is None else value.detach().cpu()
        for field, value in zip(metadata._fields, metadata, strict=True)
    }


def _parameter_gradients(model: torch.nn.Module) -> list[tuple[str, torch.Tensor | None]]:
    return [
        (name, None if parameter.grad is None else parameter.grad.detach().cpu())
        for name, parameter in model.named_parameters()
    ]


def _gpu_pack(hidden_size: int) -> tuple[Any, Any, torch.Tensor]:
    module = importlib.import_module("cosmos_framework.runtime.manifests.mot")
    packed_sequence = torch.randn(
        5,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )  # [N_tokens,hidden_size]
    pack, attention_mask, natten_metadata_list = module.build_packed_sequence(
        "two_way",
        packed_sequence=packed_sequence,
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=[2, 1, 1, 1],
        sample_lens=[3, 2],
        packed_und_token_indexes=torch.tensor([0, 1, 3], device="cuda", dtype=torch.long),  # [N_und]
        packed_gen_token_indexes=torch.tensor([2, 4], device="cuda", dtype=torch.long),  # [N_gen]
        num_heads=8,
        head_dim=64,
        num_layers=1,
        is_image_batch=True,
    )
    assert natten_metadata_list is None
    pack["causal_seq"] = pack["causal_seq"].detach().clone().requires_grad_(True)  # [N_und,hidden_size]
    pack["full_only_seq"] = pack["full_only_seq"].detach().clone().requires_grad_(True)  # [N_gen,hidden_size]
    position_ids = torch.tensor([0, 1, 2, 0, 1], device="cuda", dtype=torch.long)  # [N_tokens]
    return pack, attention_mask, position_ids


def _cache_class() -> type[Any]:
    module = importlib.import_module("cosmos_framework.inference.optimization.cache")
    return module.ReasonerKVCache


def _place_model_for_gpu(model: torch.nn.Module) -> torch.nn.Module:
    model = model.to(device="cuda")
    for parameter in model.parameters():
        if parameter.is_floating_point():
            parameter.data = parameter.data.to(dtype=torch.bfloat16)
    return model.train()


def _capture_error(call: Any) -> tuple[str, str]:
    try:
        call()
    except Exception as error:
        return type(error).__name__, str(error)
    raise AssertionError("Expected an exception")


def _constructor_kwargs(unified: Any, family: str) -> dict[str, Any]:
    if family != "moe":
        return {}
    return {"lbl_config": unified.LBLConfig(method="sample", coeff_und=0.1, coeff_gen=0.2)}


def _state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _assert_tensor_mapping_same(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    assert list(left) == list(right)
    for name in left:
        assert left[name].dtype == right[name].dtype, name
        assert torch.equal(left[name], right[name]), name


@pytest.mark.L0
@pytest.mark.CPU
def test_reasoner_adapter_methods_match_committed_port_defaults() -> None:
    teacher = inspect.signature(MoTTeacherForcedReasonerAdapter.teacher_forced_forward)
    assert list(teacher.parameters) == [
        "self",
        "pack",
        "attention_mask",
        "position_ids",
        "natten_metadata_list",
        "memory",
    ]
    assert all(parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in teacher.parameters.values())
    assert teacher.parameters["pack"].default is inspect.Parameter.empty
    assert teacher.parameters["attention_mask"].default is inspect.Parameter.empty
    assert teacher.parameters["position_ids"].default is inspect.Parameter.empty
    assert teacher.parameters["natten_metadata_list"].default is None
    assert teacher.parameters["memory"].default is None

    cached = inspect.signature(MoTCachedReasonerAdapter.cached_hidden_state_forward)
    assert list(cached.parameters) == [
        "self",
        "input_ids",
        "cache",
        "position_ids",
        "inputs_embeds",
        "visual_pos_masks",
        "deepstack_visual_embeds",
    ]
    assert all(parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in cached.parameters.values())
    assert cached.parameters["input_ids"].default is inspect.Parameter.empty
    assert cached.parameters["cache"].default is inspect.Parameter.empty
    for name in ("position_ids", "inputs_embeds", "visual_pos_masks", "deepstack_visual_embeds"):
        assert cached.parameters[name].default is None


@pytest.mark.parametrize("family", ["dense", "moe", "nemotron"])
@pytest.mark.L0
@pytest.mark.CPU
def test_reasoner_adapters_are_plain_views_with_source_errors(family: str) -> None:
    unified, classes = _modules()
    torch.manual_seed(27300)
    model = classes[family](
        _config(unified, family, include_gen_pathway=True),
        **_constructor_kwargs(unified, family),
    )
    model.init_moe()
    state_before = _state(model)
    parameter_ids = [id(parameter) for parameter in model.parameters()]
    buffer_ids = [id(buffer) for buffer in model.buffers()]
    tied_before = model.lm_head.weight is model.get_input_embeddings().weight

    teacher = MoTTeacherForcedReasonerAdapter(model)
    cached = MoTCachedReasonerAdapter(model.model)
    assert not isinstance(teacher, torch.nn.Module)
    assert not isinstance(cached, torch.nn.Module)
    assert vars(teacher) == {"module": model}
    assert vars(cached) == {"module": model.model}
    for adapter in (teacher, cached):
        assert not hasattr(adapter, "parameters")
        assert not hasattr(adapter, "buffers")
        assert not hasattr(adapter, "state_dict")
        assert not hasattr(adapter, "cache")

    position_ids = torch.zeros(1, dtype=torch.long)
    invalid_pack = object()
    direct_teacher_error = _capture_error(lambda: model(invalid_pack, attention_mask=None, position_ids=position_ids))
    adapter_teacher_error = _capture_error(
        lambda: teacher.teacher_forced_forward(invalid_pack, attention_mask=None, position_ids=position_ids)
    )
    assert adapter_teacher_error == direct_teacher_error

    direct_cached_error = _capture_error(lambda: model.model.reasoner_forward(input_ids=None, cache=None))
    adapter_cached_error = _capture_error(lambda: cached.cached_hidden_state_forward(input_ids=None, cache=None))
    assert adapter_cached_error == direct_cached_error
    assert [id(parameter) for parameter in model.parameters()] == parameter_ids
    assert [id(buffer) for buffer in model.buffers()] == buffer_ids
    assert (model.lm_head.weight is model.get_input_embeddings().weight) is tied_before
    _assert_tensor_mapping_same(_state(model), state_before)


def _teacher_result(model: torch.nn.Module, *, through_adapter: bool) -> dict[str, Any]:
    torch.manual_seed(27301)
    pack, attention_mask, position_ids = _gpu_pack(hidden_size=512)
    model.zero_grad(set_to_none=True)
    state_before = _state(model)
    calls: list[str] = []
    returned: list[Any] = []

    def pre_hook(
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        assert args == (pack,)
        assert kwargs == {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "natten_metadata_list": None,
            "memory": None,
        }
        calls.append("pre")

    def post_hook(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
        calls.append("post")
        returned.append(output)

    cpu_rng_before = torch.get_rng_state().clone()
    cuda_rng_before = torch.cuda.get_rng_state().cpu().clone()
    if through_adapter:
        pre_handle = model.register_forward_pre_hook(pre_hook, with_kwargs=True)
        post_handle = model.register_forward_hook(post_hook)
        try:
            result = MoTTeacherForcedReasonerAdapter(model).teacher_forced_forward(
                pack,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            output, metadata = result
        finally:
            pre_handle.remove()
            post_handle.remove()
        assert calls == ["pre", "post"]
        assert returned[0] is result
    else:
        output, metadata = model(
            pack,
            attention_mask=attention_mask,
            position_ids=position_ids,
            natten_metadata_list=None,
            memory=None,
        )
    objective = output["causal_seq"].square().sum() + output["full_only_seq"].square().sum()
    objective.backward()
    gradients = _parameter_gradients(model)
    assert any(gradient is not None and bool(torch.count_nonzero(gradient)) for _, gradient in gradients)
    assert pack["causal_seq"].grad is not None
    assert pack["full_only_seq"].grad is not None
    _assert_tensor_mapping_same(_state(model), state_before)
    return {
        "und": output["causal_seq"].detach().cpu(),
        "gen": output["full_only_seq"].detach().cpu(),
        "und_grad": pack["causal_seq"].grad.detach().cpu(),
        "gen_grad": pack["full_only_seq"].grad.detach().cpu(),
        "metadata_order": list(metadata),
        "metadata": {name: _metadata(value) for name, value in metadata.items()},
        "parameter_gradients": gradients,
        "cpu_rng_before": cpu_rng_before,
        "cuda_rng_before": cuda_rng_before,
        "cpu_rng_after": torch.get_rng_state().clone(),
        "cuda_rng_after": torch.cuda.get_rng_state().cpu().clone(),
        "objective": objective.detach().cpu(),
    }


def _cached_result(model: torch.nn.Module, *, through_adapter: bool) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    cache = _cache_class().empty(num_layers=len(model.model.layers))
    prefill_ids = torch.tensor([[1, 2]], device="cuda", dtype=torch.long)
    decode_ids = torch.tensor([[3]], device="cuda", dtype=torch.long)
    state_before = _state(model)
    calls: list[dict[str, Any]] = []
    returned: list[torch.Tensor] = []
    adapter = MoTCachedReasonerAdapter(model.model)
    original = model.model.reasoner_forward
    had_instance_method = "reasoner_forward" in vars(model.model)
    previous_instance_method = vars(model.model).get("reasoner_forward")

    def observed(**kwargs: Any) -> torch.Tensor:
        calls.append(kwargs)
        output = original(**kwargs)
        returned.append(output)
        return output

    cpu_rng_before = torch.get_rng_state().clone()
    cuda_rng_before = torch.cuda.get_rng_state().cpu().clone()
    if through_adapter:
        model.model.reasoner_forward = observed
        try:
            prefill = adapter.cached_hidden_state_forward(prefill_ids, cache)
            decode = adapter.cached_hidden_state_forward(decode_ids, cache)
        finally:
            if had_instance_method:
                model.model.reasoner_forward = previous_instance_method
            else:
                del model.model.reasoner_forward
        assert prefill is returned[0]
        assert decode is returned[1]
        assert calls == [
            {
                "input_ids": prefill_ids,
                "cache": cache,
                "position_ids": None,
                "inputs_embeds": None,
                "visual_pos_masks": None,
                "deepstack_visual_embeds": None,
            },
            {
                "input_ids": decode_ids,
                "cache": cache,
                "position_ids": None,
                "inputs_embeds": None,
                "visual_pos_masks": None,
                "deepstack_visual_embeds": None,
            },
        ]
    else:
        prefill = original(input_ids=prefill_ids, cache=cache)
        decode = original(input_ids=decode_ids, cache=cache)
    objective = prefill.square().sum() + decode.square().sum()
    objective.backward()
    gradients = _parameter_gradients(model)
    assert any(gradient is not None and bool(torch.count_nonzero(gradient)) for _, gradient in gradients)
    _assert_tensor_mapping_same(_state(model), state_before)
    return {
        "prefill": prefill.detach().cpu(),
        "decode": decode.detach().cpu(),
        "seq_len": cache.seq_len,
        "keys": [value.detach().cpu() for value in cache.keys],
        "values": [value.detach().cpu() for value in cache.values],
        "parameter_gradients": gradients,
        "cpu_rng_before": cpu_rng_before,
        "cuda_rng_before": cuda_rng_before,
        "cpu_rng_after": torch.get_rng_state().clone(),
        "cuda_rng_after": torch.cuda.get_rng_state().cpu().clone(),
        "objective": objective.detach().cpu(),
        "adapter_state": vars(adapter),
    }


def _multimodal_cached_result(model: torch.nn.Module, *, through_adapter: bool) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    cache = _cache_class().empty(num_layers=len(model.model.layers))
    token_ids = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.long)
    inputs_embeds = model.get_input_embeddings()(token_ids).detach().clone().requires_grad_(True)
    position_ids = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.long)
    visual_pos_masks = torch.tensor([[False, True, False]], device="cuda")
    torch.manual_seed(27302)
    deepstack_visual_embeds = [
        torch.randn(
            1,
            inputs_embeds.shape[-1],
            device="cuda",
            dtype=inputs_embeds.dtype,
            requires_grad=True,
        )
    ]
    state_before = _state(model)
    calls: list[dict[str, Any]] = []
    returned: list[torch.Tensor] = []
    adapter = MoTCachedReasonerAdapter(model.model)
    original = model.model.reasoner_forward
    had_instance_method = "reasoner_forward" in vars(model.model)
    previous_instance_method = vars(model.model).get("reasoner_forward")

    def observed(**kwargs: Any) -> torch.Tensor:
        calls.append(kwargs)
        output = original(**kwargs)
        returned.append(output)
        return output

    kwargs = {
        "input_ids": None,
        "cache": cache,
        "position_ids": position_ids,
        "inputs_embeds": inputs_embeds,
        "visual_pos_masks": visual_pos_masks,
        "deepstack_visual_embeds": deepstack_visual_embeds,
    }
    cpu_rng_before = torch.get_rng_state().clone()
    cuda_rng_before = torch.cuda.get_rng_state().cpu().clone()
    if through_adapter:
        model.model.reasoner_forward = observed
        try:
            output = adapter.cached_hidden_state_forward(**kwargs)
        finally:
            if had_instance_method:
                model.model.reasoner_forward = previous_instance_method
            else:
                del model.model.reasoner_forward
        assert returned[0] is output
        assert len(calls) == 1
        assert calls[0]["input_ids"] is None
        assert calls[0]["cache"] is cache
        assert calls[0]["position_ids"] is position_ids
        assert calls[0]["inputs_embeds"] is inputs_embeds
        assert calls[0]["visual_pos_masks"] is visual_pos_masks
        assert calls[0]["deepstack_visual_embeds"] is deepstack_visual_embeds
    else:
        output = original(**kwargs)
    objective = output.square().sum()
    objective.backward()
    gradients = _parameter_gradients(model)
    assert inputs_embeds.grad is not None and bool(torch.count_nonzero(inputs_embeds.grad))
    assert deepstack_visual_embeds[0].grad is not None
    assert bool(torch.count_nonzero(deepstack_visual_embeds[0].grad))
    assert any(gradient is not None and bool(torch.count_nonzero(gradient)) for _, gradient in gradients)
    _assert_tensor_mapping_same(_state(model), state_before)
    return {
        "output": output.detach().cpu(),
        "inputs_embeds_grad": inputs_embeds.grad.detach().cpu(),
        "deepstack_grad": deepstack_visual_embeds[0].grad.detach().cpu(),
        "seq_len": cache.seq_len,
        "keys": [value.detach().cpu() for value in cache.keys],
        "values": [value.detach().cpu() for value in cache.values],
        "parameter_gradients": gradients,
        "cpu_rng_before": cpu_rng_before,
        "cuda_rng_before": cuda_rng_before,
        "cpu_rng_after": torch.get_rng_state().clone(),
        "cuda_rng_after": torch.cuda.get_rng_state().cpu().clone(),
        "objective": objective.detach().cpu(),
        "adapter_state": vars(adapter),
    }


def _assert_same(left: Any, right: Any, path: str = "root") -> None:
    assert type(left) is type(right), (path, type(left), type(right))
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape, path
        assert left.dtype == right.dtype, path
        torch.testing.assert_close(left, right)
    elif isinstance(left, dict):
        assert list(left) == list(right), path
        for key in left:
            _assert_same(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            _assert_same(left_item, right_item, f"{path}[{index}]")
    else:
        assert left == right, path


@pytest.mark.parametrize("family", ["dense", "moe", "nemotron"])
@pytest.mark.L1
@pytest.mark.GPU
def test_real_three_family_reasoner_adapter_computation_matches_direct(family: str) -> None:
    unified, classes = _modules()
    torch.manual_seed(27300)
    model = _place_model_for_gpu(
        classes[family](_gpu_config(unified, family), **_constructor_kwargs(unified, family))
    ).eval()
    model.init_moe()
    state_before = _state(model)
    parameter_ids = [id(parameter) for parameter in model.parameters()]
    buffer_ids = [id(buffer) for buffer in model.buffers()]
    tied_before = model.lm_head.weight is model.get_input_embeddings().weight

    direct_teacher = _teacher_result(model, through_adapter=False)
    adapter_teacher = _teacher_result(model, through_adapter=True)
    _assert_same(direct_teacher, adapter_teacher)

    direct_cached = _cached_result(model, through_adapter=False)
    adapter_cached = _cached_result(model, through_adapter=True)
    assert adapter_cached["adapter_state"] == {"module": model.model}
    _assert_same(direct_cached, adapter_cached)

    direct_multimodal = _multimodal_cached_result(model, through_adapter=False)
    adapter_multimodal = _multimodal_cached_result(model, through_adapter=True)
    assert adapter_multimodal["adapter_state"] == {"module": model.model}
    _assert_same(direct_multimodal, adapter_multimodal)

    assert [id(parameter) for parameter in model.parameters()] == parameter_ids
    assert [id(buffer) for buffer in model.buffers()] == buffer_ids
    assert (model.lm_head.weight is model.get_input_embeddings().weight) is tied_before
    _assert_tensor_mapping_same(_state(model), state_before)
