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


from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.callbacks.sigma_loss_analysis import SigmaLossAnalysis
from cosmos_framework.generation.diffusion.process import RectifiedFlow
from cosmos_framework.trainer.pipelines.mot.losses import compute_flow_matching_loss


class _StubModel:
    """Stands in for the model, which the callback only asks to classify the batch."""

    def __init__(self, is_image: bool = False) -> None:
        self._is_image = is_image

    def is_image_batch(self, data_batch: dict[str, Any]) -> bool:
        return self._is_image


@pytest.mark.L0
@pytest.mark.parametrize("count", [1, 36, 58, 66])
@pytest.mark.parametrize("mixed_items", [False, True])
def test_fully_conditioned_vision_loss_keeps_callback_items_aligned(count: int, mixed_items: bool) -> None:
    # Pure Policy/ID packs have vision items but no noisy vision tokens. Use
    # the real loss producer, including its zero-gradient FSDP dummy branch.
    predictions = [torch.ones(1, 2, 1, 1, requires_grad=True) for _ in range(count)]
    sigma = torch.linspace(0.1, 0.9, count).reshape(count, 1)
    scalar, per_item = compute_flow_matching_loss(
        pred=predictions,
        target=[torch.zeros_like(prediction) for prediction in predictions],
        condition_mask=[torch.ones(2, 1, 1) for _ in predictions],
        timesteps=sigma * 1000,
        has_valid_tokens=False,
        rectified_flow=RectifiedFlow(velocity_field=torch.nn.Identity()),
        tensor_kwargs_fp32={"dtype": torch.float32, "device": "cpu"},
    )
    output = {"sigma": sigma, "flow_matching_loss_vision_per_instance": per_item}
    if mixed_items:
        output["vision_is_image"] = [index % 2 == 0 for index in range(count)]
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    callback.on_training_step_end(_StubModel(), {}, output, scalar, iteration=1)
    cached_losses = torch.cat([callback.image_cache.get_arrays()[1], callback.video_cache.get_arrays()[1]])
    assert cached_losses.numel() == count
    assert torch.count_nonzero(cached_losses) == 0
    scalar.backward()
    for prediction in predictions:
        assert prediction.grad is not None
        assert torch.count_nonzero(prediction.grad) == 0


@pytest.mark.L0
def test_mixed_step_bins_vision_items_using_cp_payload_identity() -> None:
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    callback.on_training_step_end(
        _StubModel(False),
        data_batch={},
        output_batch={
            "sigma": torch.tensor([[0.2], [0.3], [0.4]]),
            "flow_matching_loss_vision_per_instance": torch.tensor([2.0, 3.0, 4.0]),
            "vision_is_image": [True, False, True],
        },
        loss=torch.tensor(0.0),
        iteration=1,
    )
    image_sigma, image_loss = callback.image_cache.get_arrays()
    video_sigma, video_loss = callback.video_cache.get_arrays()
    torch.testing.assert_close(image_sigma, torch.tensor([0.2, 0.4], dtype=torch.bfloat16))
    torch.testing.assert_close(image_loss, torch.tensor([2.0, 4.0], dtype=torch.bfloat16))
    torch.testing.assert_close(video_sigma, torch.tensor([0.3], dtype=torch.bfloat16))
    torch.testing.assert_close(video_loss, torch.tensor([3.0], dtype=torch.bfloat16))


@pytest.mark.L0
def test_vision_less_step_caches_nothing_rather_than_pairing_an_empty_sigma() -> None:
    """A LiDAR-only step reaches this callback with an empty sigma and a one-element loss.

    ``training_step`` writes the "sigma" key on every step, so it is an empty ``[0,T]``
    tensor here rather than None, while the vision loss is still the scalar dummy that
    keeps the camera projections in the FSDP graph. Testing presence alone let that pair
    through to ``_SigmaLossCache.add``, which rejected it for a numel mismatch on the
    first step of the run.
    """
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    sigma = torch.empty((0, 4))  # [0,4]  as _expand_per_sample_to_per_vision_item returns
    fm_loss_per_instance = torch.zeros(1)  # [1]  the vision dummy

    callback.on_training_step_end(
        _StubModel(),
        data_batch={"lidar": [torch.zeros(1)]},
        output_batch={"sigma": sigma, "flow_matching_loss_vision_per_instance": fm_loss_per_instance},
        loss=torch.tensor(0.0),
        iteration=1,
    )

    assert callback.video_cache.sigma_list == []
    assert callback.image_cache.sigma_list == []


@pytest.mark.L0
def test_vision_step_still_caches_the_pair() -> None:
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    sigma = torch.rand(2, 4)  # [2,4]
    fm_loss_per_instance = torch.rand(2)  # [2]

    callback.on_training_step_end(
        _StubModel(),
        data_batch={"video": [torch.zeros(1)]},
        output_batch={"sigma": sigma, "flow_matching_loss_vision_per_instance": fm_loss_per_instance},
        loss=torch.tensor(0.0),
        iteration=1,
    )

    cached_sigma, cached_loss = callback.video_cache.get_arrays()
    assert cached_sigma.numel() == 2  # reduced from [2,4] by the mean over the time axis
    assert cached_loss.numel() == 2
    assert callback.image_cache.sigma_list == []


@pytest.mark.L0
def test_multivision_item_sigma_reduces_to_sample_level_loss() -> None:
    """Multi-camera/action batches log sample-level sigma against sample-level loss."""
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    sigma = torch.tensor(
        [
            [0.1, 0.3],  # item 0 -> 0.2
            [0.5, 0.7],  # item 1 -> 0.6; sample 0 mean -> 0.4
            [0.2, 0.4],  # sample 1 mean -> 0.3
        ]
    )
    fm_loss_per_instance = torch.tensor([1.5, 2.5])

    callback.on_training_step_end(
        _StubModel(),
        data_batch={"video": [torch.zeros(1)], "num_vision_items_per_sample": [2, 1]},
        output_batch={"sigma": sigma, "flow_matching_loss_vision_per_instance": fm_loss_per_instance},
        loss=torch.tensor(0.0),
        iteration=1,
    )

    cached_sigma, cached_loss = callback.video_cache.get_arrays()
    torch.testing.assert_close(cached_sigma.float(), torch.tensor([0.4, 0.3]), rtol=0.0, atol=1e-3)
    torch.testing.assert_close(cached_loss.float(), fm_loss_per_instance, rtol=0.0, atol=1e-3)


@pytest.mark.L0
def test_fully_conditioned_multicamera_sample_bins_with_item_level_flags() -> None:
    """Two camera items, one dummy sample loss and item-level flags (fully conditioned ID).

    The sigmas reduce to one sample-level value; the item-level ``vision_is_image`` flags
    must reduce with them instead of indexing the reduced tensors (IndexError before).
    """
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    for data_batch in ({"num_vision_items_per_sample": [2]}, {}):  # with and without item metadata
        callback.on_training_step_end(
            _StubModel(),
            data_batch=data_batch,
            output_batch={
                "sigma": torch.tensor([[0.2], [0.4]]),  # [2,1]  one entry per camera item
                "flow_matching_loss_vision_per_instance": torch.zeros(1),  # [1]  sample-level
                "vision_is_image": [False, False],
            },
            loss=torch.tensor(0.0),
            iteration=1,
        )

    video_sigma, video_loss = callback.video_cache.get_arrays()
    torch.testing.assert_close(video_sigma.float(), torch.tensor([0.3, 0.3]), rtol=0.0, atol=1e-3)
    assert video_loss.numel() == 2
    image_sigma, _ = callback.image_cache.get_arrays()
    assert image_sigma.numel() == 0


@pytest.mark.L0
def test_multivision_sample_flags_follow_the_sample_reduction() -> None:
    """Items [image, image | video] in two samples bin as one image and one video sample."""
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)
    callback.on_training_step_end(
        _StubModel(),
        data_batch={"num_vision_items_per_sample": [2, 1]},
        output_batch={
            "sigma": torch.tensor([[0.1], [0.3], [0.7]]),  # [3,1]
            "flow_matching_loss_vision_per_instance": torch.tensor([1.5, 2.5]),  # [2]
            "vision_is_image": [True, True, False],
        },
        loss=torch.tensor(0.0),
        iteration=1,
    )

    image_sigma, image_loss = callback.image_cache.get_arrays()
    video_sigma, video_loss = callback.video_cache.get_arrays()
    torch.testing.assert_close(image_sigma.float(), torch.tensor([0.2]), rtol=0.0, atol=1e-3)
    torch.testing.assert_close(image_loss.float(), torch.tensor([1.5]), rtol=0.0, atol=1e-3)
    torch.testing.assert_close(video_sigma.float(), torch.tensor([0.7]), rtol=0.0, atol=1e-3)
    torch.testing.assert_close(video_loss.float(), torch.tensor([2.5]), rtol=0.0, atol=1e-3)


@pytest.mark.L0
def test_mismatched_non_empty_sigma_and_loss_still_raise() -> None:
    """The count test skips the vision-less case without muting a genuine mismatch."""
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)

    with pytest.raises(ValueError, match="same number of elements"):
        callback.on_training_step_end(
            _StubModel(),
            data_batch={"video": [torch.zeros(1)]},
            output_batch={"sigma": torch.rand(3), "flow_matching_loss_vision_per_instance": torch.rand(2)},
            loss=torch.tensor(0.0),
            iteration=1,
        )


@pytest.mark.L0
def test_missing_vision_callback_payload_still_raises() -> None:
    callback = SigmaLossAnalysis(every_n=500, every_n_viz=500)

    with pytest.raises(KeyError, match="sigma"):
        callback.on_training_step_end(
            _StubModel(),
            data_batch={"video": [torch.zeros(1)]},
            output_batch={"flow_matching_loss_vision_per_instance": torch.zeros(1)},
            loss=torch.tensor(0.0),
            iteration=1,
        )


@pytest.mark.L0
@pytest.mark.parametrize("mode", ["sample_only", "skip_model_update"])
def test_a_run_without_training_steps_has_nothing_to_bin(mode: str) -> None:
    """``trainer.sample_only`` / ``skip_model_update`` pass an empty output: no KeyError, nothing cached or gathered."""
    callback = SigmaLossAnalysis(every_n=1, every_n_viz=1)
    callback.config = SimpleNamespace(trainer=SimpleNamespace(**{mode: True}))

    callback.on_training_step_end(
        _StubModel(), data_batch={"video": [torch.zeros(1)]}, output_batch={}, loss=torch.tensor(0.0), iteration=1
    )
    assert callback.image_cache.get_arrays()[1].numel() == 0
    assert callback.video_cache.get_arrays()[1].numel() == 0
