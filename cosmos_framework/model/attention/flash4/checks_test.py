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

"""CPU checks for Flash4 architecture support and kernel restrictions."""

from functools import partial
from unittest.mock import patch

import pytest
import torch

from cosmos_framework.model.attention.flash4 import get_flash4_version
from cosmos_framework.model.attention.flash4.checks import flash4_attention_check
from cosmos_framework.model.attention.flash4.meta import get_bwd_dtypes, get_fwd_dtypes
from cosmos_framework.model.attention.masks import CausalType

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("arch_tag", [80, 89, 90, 100, 103, 110, 120, 121])
def test_flash4_architecture_dtypes(arch_tag: int) -> None:
    expected = [torch.float16, torch.bfloat16] if arch_tag in (90, 100, 103, 110) else []
    assert get_fwd_dtypes(arch_tag) == expected
    assert get_bwd_dtypes(arch_tag) == expected


@pytest.mark.parametrize(
    "arch_tag,head_dim,head_dim_v,heads_kv,requires_grad,supported",
    [
        (90, 128, 128, 2, True, True),
        (90, 192, 128, 8, True, True),
        (90, 192, 128, 2, True, False),
        (90, 192, 128, 2, False, True),
        (90, 256, 256, 8, True, False),
        (90, 256, 256, 8, False, True),
        (100, 256, 256, 2, True, True),
        (103, 192, 128, 2, True, True),
        (90, 24, 24, 8, True, False),
        (90, 24, 24, 8, False, True),
    ],
)
def test_flash4_kernel_restrictions(
    arch_tag: int,
    head_dim: int,
    head_dim_v: int,
    heads_kv: int,
    requires_grad: bool,
    supported: bool,
) -> None:
    # Exercise production validation without importing or launching a CUDA kernel.
    with (
        patch("cosmos_framework.model.attention.flash4.checks.FLASH4_SUPPORTED", True),
        patch("cosmos_framework.model.attention.flash4.checks.get_arch_tag", return_value=arch_tag),
    ):
        assert (
            flash4_attention_check(
                query_shape=torch.Size((1, 128, 8, head_dim)),
                key_shape=torch.Size((1, 128, heads_kv, head_dim)),
                value_shape=torch.Size((1, 128, heads_kv, head_dim_v)),
                dtype=torch.bfloat16,
                device=torch.device("cuda"),
                requires_grad=requires_grad,
                is_causal=False,
                causal_type=CausalType.BottomRight,
                is_varlen=True,
            )
            is supported
        )


def test_flash4_rejects_top_left_cache_mask() -> None:
    # A shorter query into a KV cache has different top-left and bottom-right visibility.
    with (
        patch("cosmos_framework.model.attention.flash4.checks.FLASH4_SUPPORTED", True),
        patch("cosmos_framework.model.attention.flash4.checks.get_arch_tag", return_value=100),
    ):
        assert not flash4_attention_check(
            query_shape=torch.Size((1, 2, 16, 128)),
            key_shape=torch.Size((1, 5, 1, 128)),
            value_shape=torch.Size((1, 5, 1, 128)),
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            requires_grad=False,
            is_causal=True,
            causal_type=CausalType.TopLeft,
            is_varlen=False,
        )


@pytest.mark.parametrize(
    "arch_tag,flash4_version,head_dim,head_dim_v,requires_grad,supported",
    [
        # flash-attn-4 >= 4.0.0b31 on Blackwell 10.x: equal unaligned head dims have a backward.
        (100, "4.0.0b31", 72, 72, True, True),
        (103, "4.0.0b37", 72, 72, True, True),
        (100, "4.0.0b37", 8, 8, True, True),
        # Unequal pairs keep the rule there: (64, 72) runs but returns wrong gradients through 4.0.0b37.
        (100, "4.0.0b37", 64, 72, True, False),
        (100, "4.0.0b37", 72, 64, True, False),
        (100, "4.0.0b37", 192, 128, True, True),
        # Older or unknown releases keep the multiple-of-32 backward rule (4.0.0b30 fails varlen GQA).
        (100, "4.0.0b30", 72, 72, True, False),
        (103, "4.0.0b24", 72, 72, True, False),
        (100, "0.0.0", 72, 72, True, False),
        (100, "4.0.0b24", 96, 96, True, True),
        # Hopper and 11.x keep the rule regardless of the release.
        (90, "4.0.0b37", 72, 72, True, False),
        (110, "4.0.0b37", 72, 72, True, False),
        # Forward-only use never depended on the backward rule.
        (100, "4.0.0b24", 72, 72, False, True),
    ],
)
def test_flash4_backward_head_dims_follow_installed_release(
    arch_tag: int,
    flash4_version: str,
    head_dim: int,
    head_dim_v: int,
    requires_grad: bool,
    supported: bool,
) -> None:
    with (
        patch("cosmos_framework.model.attention.flash4.checks.FLASH4_SUPPORTED", True),
        patch("cosmos_framework.model.attention.flash4.checks.FLASH4_VERSION", flash4_version),
        patch("cosmos_framework.model.attention.flash4.checks.get_arch_tag", return_value=arch_tag),
    ):
        assert (
            flash4_attention_check(
                query_shape=torch.Size((1, 128, 8, head_dim)),
                key_shape=torch.Size((1, 128, 8, head_dim)),
                value_shape=torch.Size((1, 128, 8, head_dim_v)),
                dtype=torch.bfloat16,
                device=torch.device("cuda"),
                requires_grad=requires_grad,
                is_causal=False,
                causal_type=CausalType.BottomRight,
                is_varlen=True,
            )
            is supported
        )


@pytest.mark.parametrize(
    "installed,expected",
    [
        ({"flash-attn-4": "4.0.0b37", "fa4": "4.0.0b1"}, "4.0.0b37"),
        ({"fa4": "4.0.0b31"}, "4.0.0b31"),
        ({}, "0.0.0"),
    ],
)
def test_flash4_version_reads_distribution_metadata(installed: dict[str, str], expected: str) -> None:
    from importlib.metadata import PackageNotFoundError

    def version(distribution: str) -> str:
        if distribution not in installed:
            raise PackageNotFoundError(distribution)
        return installed[distribution]

    with patch("importlib.metadata.version", side_effect=version):
        assert get_flash4_version() == expected


@pytest.mark.parametrize("arch_tag", [100, 103])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_varlen", [False, True])
@pytest.mark.parametrize(
    "head_dim,requires_grad,deterministic,supported",
    [(256, True, True, False), (256, True, False, True), (256, False, True, True), (128, True, True, True)],
)
def test_flash4_deterministic_backward_restrictions(
    arch_tag: int,
    dtype: torch.dtype,
    is_varlen: bool,
    head_dim: int,
    requires_grad: bool,
    deterministic: bool,
    supported: bool,
) -> None:
    with (
        patch("cosmos_framework.model.attention.flash4.checks.FLASH4_SUPPORTED", True),
        patch("cosmos_framework.model.attention.flash4.checks.get_arch_tag", return_value=arch_tag),
    ):
        check = partial(
            flash4_attention_check,
            query_shape=torch.Size((1, 128, 8, head_dim)),
            key_shape=torch.Size((1, 128, 8, head_dim)),
            value_shape=torch.Size((1, 128, 8, head_dim)),
            dtype=dtype,
            device=torch.device("cuda"),
            requires_grad=requires_grad,
            is_causal=False,
            causal_type=CausalType.BottomRight,
            is_varlen=is_varlen,
            deterministic=deterministic,
        )
        assert check() is supported
        if not supported:
            with pytest.raises(ValueError, match="does not support deterministic backward with head dim 256"):
                check(raise_error=True)
