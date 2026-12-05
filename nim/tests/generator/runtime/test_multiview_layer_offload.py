# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The multiview pipeline's VAE offload gate and residency, on a GPU, in the engine image."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
from torch import nn

multiview = pytest.importorskip("vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview")
Cosmos3MultiviewPipeline = multiview.Cosmos3MultiviewPipeline


def test_environment_gate():
    deployment = dict(cameras=[], cross_view_past_window_seconds=0.4)

    def init_without_weights(self, **kwargs):
        nn.Module.__init__(self)
        self.device = torch.device("cuda:0")
        self.transformer = nn.Module()

    key = "VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD"
    with (
        patch.object(multiview, "_validated_multiview_deployment_config", return_value=deployment),
        patch.object(multiview, "validate_multiview_parallel_config"),
        patch.object(Cosmos3MultiviewPipeline, "_resolve_attention_backend", return_value="maskless"),
        patch.object(Cosmos3MultiviewPipeline.__bases__[0], "__init__", init_without_weights),
    ):
        for mode in ("none", "model", "layer"):
            config = SimpleNamespace(tf_model_config={}, parallel_config=None,
                                     enable_session_state_manager=False,
                                     enable_cpu_offload=mode == "model",
                                     enable_layerwise_offload=mode == "layer")
            for value in (None, "0", "1"):
                with patch.dict(os.environ):
                    os.environ.pop(key, None)
                    if value is not None:
                        os.environ[key] = value
                    pipeline = Cosmos3MultiviewPipeline(od_config=config)
                    assert pipeline._vae_offload == (value == "1")


def _check_vae_residency_and_output(enabled, fail):
    pipeline = Cosmos3MultiviewPipeline.__new__(Cosmos3MultiviewPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device('cuda:0')
    pipeline._vae_offload = enabled
    pipeline.vae = nn.Linear(3, 2).to('cpu' if enabled else 'cuda')
    weights = {k: v.detach().cpu().clone() for k, v in pipeline.vae.state_dict().items()}
    x = torch.ones(1, 3, device='cuda')
    try:
        with pipeline._vae_on_device('vae'):
            assert pipeline.vae.weight.is_cuda
            actual = pipeline.vae(x)
            if fail:
                raise RuntimeError('decode failed')
    except RuntimeError as exc:
        assert fail and str(exc) == 'decode failed'
    assert pipeline.vae.weight.device.type == ('cpu' if enabled else 'cuda')
    torch.testing.assert_close(actual.cpu(), torch.nn.functional.linear(x.cpu(), weights['weight'], weights['bias']))
    for key, value in pipeline.vae.state_dict().items():
        torch.testing.assert_close(value.cpu(), weights[key], rtol=0, atol=0)


def test_vae_residency_and_output():
    for enabled in (False, True):
        for fail in (False, True):
            _check_vae_residency_and_output(enabled, fail)

