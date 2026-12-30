# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: the plain-scalar-sequence predicate the payload walkers share."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

from cosmos_framework.posttrain.utils.scalar import is_plain_scalar_sequence

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Pair(NamedTuple):
    a: int
    b: int


class _IntList(list):
    pass


class _Int(int):
    pass


def test_plain_scalar_sequence_takes_exact_builtin_scalars_only() -> None:
    for plain in ([1, 2], [1.0, -0.5], ("a", None, True), [0, 1.5, "x", None, False]):
        assert is_plain_scalar_sequence(plain)
    for other in (
        [],
        (),
        [[1]],
        [1, object()],
        [np.float64(1.0)],
        [1.0, np.float64(1.0)],  # a numpy scalar after a plain one
        [0, True, _Int(1)],  # an int subclass after plain ones
        _Pair(1, 2),
        _IntList([1]),
        {1, 2},
        "abc",
        None,
    ):
        assert not is_plain_scalar_sequence(other)
