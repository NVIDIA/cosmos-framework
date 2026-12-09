# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU lookahead preserves delivered order across finite-loader boundaries."""

from typing import Any

import pytest

from cosmos_framework.trainer.trainer import AccumulationDataWindow

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_accumulation_window_spans_epochs_without_replaying_delivered_batches() -> None:
    window = AccumulationDataWindow()
    prepared: list[list[int]] = []

    def prepare(batches: tuple[dict[str, Any], ...]) -> None:
        prepared.append([batch["id"] for batch in batches])

    assert window.fetch(iter([{"id": 0}, {"id": 1}]), 3, prepare) == (None, True)
    assert not prepared
    next_epoch = iter([{"id": 2}, {"id": 3}, {"id": 4}, {"id": 5}])
    for expected in range(3):
        assert window.fetch(next_epoch, 3, prepare) == ({"id": expected}, False)
    assert prepared == [[0, 1, 2]]
    assert not window.batches
    for expected in range(3, 6):
        assert window.fetch(next_epoch, 3, prepare) == ({"id": expected}, False)
    assert prepared == [[0, 1, 2], [3, 4, 5]]
    assert not window.batches


def test_empty_loader_cannot_spin_forever_with_an_incomplete_window() -> None:
    window = AccumulationDataWindow()

    def prepare(batches: tuple[dict[str, Any], ...]) -> None:
        raise AssertionError("An incomplete window must not prepare an objective")

    assert window.fetch(iter([{"id": 0}]), 3, prepare) == (None, True)
    with pytest.raises(RuntimeError, match="empty dataloader"):
        window.fetch(iter([]), 3, prepare)
