# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.callbacks.pack_cost_profile import PackCostProfile

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_profile_metadata_tracks_both_gas_slots(tmp_path: Path) -> None:
    callback = PackCostProfile(str(tmp_path))
    callback.trainer = SimpleNamespace(
        config=SimpleNamespace(trainer=SimpleNamespace(grad_accum_iter=2)), grad_accum_iter=0
    )
    data = dict(
        seq_lens=[3, 5],
        offline_pack_local_id=7,
        visual_patches=8,
        visual_patch_square_sum=32,
        offline_pack_source_manifest_sha256="ab" * 32,
    )
    callback.on_training_step_batch_start(None, data, iteration=20)
    assert callback._current["iteration"] == 40
    assert callback._current["source_manifest_sha256"] == "ab" * 32
    assert callback._current["tokens"] == 8
    assert callback._current["sum_len_sq"] == 34
    callback.trainer.grad_accum_iter = 1
    callback.on_training_step_batch_start(None, data, iteration=20)
    assert callback._current["iteration"] == 41
