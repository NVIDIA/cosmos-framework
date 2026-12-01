# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiview attention settings: the engine's automatic backend and the maskless kernel rule."""

import pytest
from conftest import host, use_host
from cosmos3_serving.configs import GeneratorConfig


def resolve(variant, sm, workers, override):
    use_host(host(sm=sm))
    return GeneratorConfig(
        core={"model_variant": variant, "num_gpus": workers},
        parallelism={"ulysses_size": workers},
        acceleration={"attention_backend": override},
    ).resolve()


@pytest.mark.parametrize(
    ("sm", "workers", "override", "expected"),
    [
        ("sm_100", 1, None, None),
        ("sm_121", 2, None, None),
        ("sm_90", 1, None, "SAGE_ATTN"),
        ("sm_100", 1, "FLASH_ATTN", "FLASH_ATTN"),
    ],
)
def test_multiview_keeps_automatic_attention_on_blackwell(sm, workers, override, expected):
    assert resolve("multiview", sm, workers, override).acceleration.attention_backend == expected


@pytest.mark.parametrize(
    ("variant", "sm", "workers", "override", "expected"),
    [
        ("multiview", "sm_90", 1, None, "sage"),
        ("multiview", "sm_90", 2, None, "sage"),
        ("multiview", "sm_80", 1, None, "sage"),
        ("multiview", "sm_100", 1, None, "fa"),
        ("multiview", "sm_100", 2, None, "fa"),
        ("multiview", "sm_90", 2, "auto", "sage"),
        ("multiview", "sm_90", 1, "FLASH_ATTN", "fa"),
        ("multiview", "sm_90", 2, "TORCH_SDPA", "fa"),
        ("multiview", "sm_100", 1, "SAGE_ATTN", "sage"),
        ("multiview", "sm_100", 2, "sage_attn", "sage"),
        ("nano", "sm_90", 1, None, None),
        ("nano", "sm_90", 1, "SAGE_ATTN", None),
    ],
)
def test_multiview_maskless_kernel_follows_attention_backend(variant, sm, workers, override, expected):
    assert resolve(variant, sm, workers, override).acceleration.multiview_maskless_kernel == expected
