# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Edge ModelOpt FP8 loading against the installed vLLM model classes."""

import pytest

pytest.importorskip("vllm")


def test_cosmos3_edge_modelopt_quantizer_weights_mapper():
    """ModelOpt/Diffusers FP8 checkpoints ship native fake-quant buffers
    (``*_quantizer._amax`` / ``._scale``) alongside the vLLM-consumable
    ``weight_scale`` / ``input_scale`` sidecars. vLLM must drop the former
    (it has no parameter for them) while keeping the latter."""
    from vllm.model_executor.models.cosmos3_edge import Cosmos3EdgeForConditionalGeneration

    mapper = Cosmos3EdgeForConditionalGeneration.hf_to_vllm_mapper

    # Native ModelOpt quantizer buffers are dropped.
    assert (
        mapper.apply_list(
            [
                "layers.0.self_attn.to_q.input_quantizer._amax",
                "layers.0.self_attn.to_q.weight_quantizer._amax",
                "layers.0.self_attn.to_q.weight_quantizer._scale",
                "layers.0.mlp.down_proj.output_quantizer._amax",
            ]
        )
        == []
    )

    # The FP8 scale sidecars vLLM actually consumes are kept and remapped.
    assert mapper.apply_list(
        [
            "layers.0.self_attn.to_q.weight",
            "layers.0.self_attn.to_q.weight_scale",
            "layers.0.self_attn.to_q.input_scale",
            "layers.0.mlp.down_proj.input_scale",
        ]
    ) == [
        "language_model.model.layers.0.mixer.qkv_proj.weight",
        "language_model.model.layers.0.mixer.qkv_proj.weight_scale",
        "language_model.model.layers.0.mixer.qkv_proj.input_scale",
        "language_model.model.layers.1.mixer.down_proj.input_scale",
    ]


def test_kv_scale_parameter_preserves_calibrated_fp32_under_bf16_default():
    import torch
    from vllm.model_executor.layers.quantization.kv_cache import KVCacheScaleParameter

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        parameter = KVCacheScaleParameter()
        calibration = torch.tensor(0.123456789, dtype=torch.float32)
        parameter.weight_loader(parameter, calibration)
        assert parameter.dtype == torch.float32
        torch.testing.assert_close(parameter, calibration, rtol=0, atol=0)
    finally:
        torch.set_default_dtype(previous)
