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

"""Scope checks for the MoT pipeline / executor split: the hook set lives on the executor only.
The existing training subset stays intact while common vision sampling is added to the executor.
The executor's module-level noising helpers are checked against their per-item forms."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.mot.executor import (
    MoTPipelineExecutor,
    _mask_noised_action_channels,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

HOOKS = (
    "training_step",
    "validation_step",
    "init_optimizer_scheduler",
    "on_train_start",
    "on_after_backward",
    "on_before_optimizer_step",
    "on_before_zero_grad",
)


def _own_methods(cls):
    return {name for name, _ in inspect.getmembers(cls, inspect.isfunction) if name != "__init__"}


@pytest.mark.L0
@pytest.mark.CPU
def test_hook_set_lives_on_the_executor_only():
    assert issubclass(MoTPipelineExecutor, Executor)
    for hook in HOOKS:
        assert callable(getattr(MoTPipelineExecutor, hook)), hook
        assert not hasattr(MoTPipeline, hook), f"pipeline must not carry the training hook {hook}"


@pytest.mark.L0
@pytest.mark.CPU
def test_executor_owns_the_cp_window_state_and_no_parameters():
    init_src = inspect.getsource(MoTPipelineExecutor.__init__)
    assert "self._cp_window_slot" in init_src and "self._cp_local_training_payload" in init_src
    assert "_cp_window_slot" not in inspect.getsource(MoTPipeline.__init__)
    assert not hasattr(MoTPipelineExecutor, "parameters")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "owner,other,names",
    [
        (
            MoTPipelineExecutor,
            MoTPipeline,
            (
                "generate_samples_from_batch",
                "_prepare_inference_data",
                "_can_reuse_inference_pack_templates",
                "_can_reuse_inference_text_kv",
                "_make_inference_text_kv_cache",
                "_duplicate_gen_data_clean",
                "_run_classifier_free_guidance",
            ),
        ),
        (
            MoTPipeline,
            MoTPipelineExecutor,
            (
                "prepare_sampling_batch",
                "_derive_include_end_of_generation_token",
                "_apply_inference_caption_plan",
                "_get_inference_text_tokens",
                "_release_inference_raw_vision",
                "_get_velocity",
                "_get_explicit_single_view_metadata",
                "_tokenize_captions",
                "tokenize_text",
                "detokenize_text",
            ),
        ),
    ],
)
def test_raw_sampling_methods_have_exactly_one_live_owner(owner: type, other: type, names: tuple[str, ...]) -> None:
    for name in names:
        assert name in vars(owner) and callable(getattr(owner, name))
        assert name not in vars(other)


@pytest.mark.L0
@pytest.mark.CPU
def test_trainer_builds_the_executor_from_config_executor_with_the_pipeline_supplied() -> None:
    """Trainer.train does `instantiate(config.executor, pipeline=pipeline)`; the LazyCall carries the executor's config."""
    from cosmos_framework.configs.core import LazyCall as L
    from cosmos_framework.configs.core import instantiate

    class _Pipeline:
        tensor_kwargs: dict[str, object] = {"device": "cpu", "dtype": torch.float32}
        config: SimpleNamespace = SimpleNamespace(
            ema=SimpleNamespace(enabled=False),
            rectified_flow_training_config=SimpleNamespace(shift=1),
            resolution="test",
            vision_gen=False,
            action_gen=False,
            sound_gen=False,
            rectified_flow_inference_config=SimpleNamespace(
                scheduler_type="unipc", num_train_timesteps=1000, shift=5, use_dynamic_shifting=False
            ),
            fixed_step_sampler_config=None,
        )

    pipeline = _Pipeline()
    executor = instantiate(L(MoTPipelineExecutor)(config=pipeline.config), pipeline=pipeline)
    assert isinstance(executor, MoTPipelineExecutor)
    assert executor.pipeline is pipeline and executor.config is not pipeline.config
    assert executor.config == pipeline.config
    assert executor.config.ema is not pipeline.config.ema
    assert executor._cp_window_slot == 0 and executor._cp_local_training_payload is None


@pytest.mark.L0
@pytest.mark.CPU
def test_executor_answers_the_moved_bodies_fp32_tensor_kwargs_lookup_with_the_pipelines():
    """RF-056 P6: ``_prepare_training_data`` at main T reads ``getattr(self, "tensor_kwargs_fp32", {})``.

    On the split executor the value lives on the pipeline; the lookup must return it, never the empty default that
    would silently skip the fp32 cast of the vision batch.
    """
    pipeline = SimpleNamespace(tensor_kwargs_fp32={"dtype": object(), "device": object()})
    executor = object.__new__(MoTPipelineExecutor)
    executor.pipeline = pipeline
    assert getattr(executor, "tensor_kwargs_fp32", {}) is pipeline.tensor_kwargs_fp32


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.GPU)])
def test_noised_action_channel_masking_matches_the_per_item_loop(device: str) -> None:
    """Zeroing past each raw action dim, then scaling by each valid mask, matches the per-item form exactly."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator().manual_seed(0)
    rows = [3, 1, 4, 2, 5]
    xt = [torch.randn(n, 6, generator=generator).to(device=device, dtype=torch.bfloat16) for n in rows]
    raw_dims: list[torch.Tensor | int | None] = [torch.tensor(4), None, 6, torch.tensor(0), torch.tensor(2)]
    masks = [(torch.rand(width, generator=generator) > 0.4) for width in (6, 3, 6, 5, 6)]  # host bool masks
    valid: list[torch.Tensor | None] = [masks[0], masks[1], None, masks[3], masks[4]]
    expected = [value.clone() for value in xt]
    for i in range(len(expected)):
        if raw_dims[i] is not None:
            expected[i][:, raw_dims[i] :] = 0
        if valid[i] is not None:
            valid_mask = valid[i].to(device=expected[i].device)
            expected[i][:, : valid_mask.numel()].mul_(valid_mask.to(dtype=expected[i].dtype))
    for masks_on_device in (False, True):
        actual = [value.clone() for value in xt]
        _mask_noised_action_channels(
            actual, raw_dims, [None if m is None else (m.to(device) if masks_on_device else m) for m in valid]
        )
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
    # Masks that do not share a dtype keep the per-item form.
    mixed = [value.clone() for value in xt]
    _mask_noised_action_channels(
        mixed, raw_dims, [None if m is None else m.float() if i else m for i, m in enumerate(valid)]
    )
    for a, e in zip(mixed, expected, strict=True):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
