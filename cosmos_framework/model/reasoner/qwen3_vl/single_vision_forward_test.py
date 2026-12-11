# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The one-vision-call forward installer on the framework-native backbones.

The forward's numerics against the stock Transformers 4.57 forward are covered through
``runtime/manifests/reasoner_patches.patch_qwen3_vl_forward`` in ``model/reasoner/adapters_test.py``.
"""

import pytest
import torch

from cosmos_framework.model.reasoner.qwen3_vl import single_vision_forward
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import Qwen3VLModel
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import Qwen3VLMoeModel


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model_cls", [Qwen3VLModel, Qwen3VLMoeModel], ids=["dense", "moe"])
def test_install_binds_the_single_vision_forward_on_native_backbones(model_cls: type[torch.nn.Module]) -> None:
    """Native backbones take the forward whatever Transformers is installed; the Transformers-only mode refuses them."""
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)

    with pytest.raises(ValueError, match="monkey patch"):
        single_vision_forward.install_single_vision_forward(model, allow_native=False)
    assert "forward" not in vars(model)

    single_vision_forward.install_single_vision_forward(model)

    bound = model.forward
    assert bound.__self__ is model
    assert bound.__func__.__module__ == single_vision_forward.__name__
