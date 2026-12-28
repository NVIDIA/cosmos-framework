# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Plain-text corpus validation and deterministic grouped source continuation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from cosmos_framework.posttrain.data.datasets.nft_grouped_prompt import NFTGroupedPromptImageDataLoader
from cosmos_framework.posttrain.roles.env import WFMDataEnv, WFMSeedContract
from cosmos_framework.posttrain.schema import WFM_CONDITIONING_KEY
from cosmos_framework.posttrain.utils.wfm import repeat_conditioning_batch


@pytest.mark.L0
@pytest.mark.CPU
def test_grouped_plain_prompts_restore_geometry_and_preserve_absent_fps(tmp_path: Path) -> None:
    payload = b"red kite\nblue boat\ngreen field\n"
    path = tmp_path / "prompts.txt"
    path.write_bytes(payload)
    kwargs = dict(
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        expected_rows=3,
        world_size=1,
        ranks_per_group=1,
        canvases=((32, 64), (64, 32)),
        seed=7,
    )
    loader = NFTGroupedPromptImageDataLoader(str(path), **kwargs)
    first = next(iter(loader))
    assert "conditioning_fps" not in first
    seed = WFMSeedContract(base_seed=7, clock="source_row", group_size=6)
    source = WFMDataEnv(loader, modality="image", ranks_per_group=1, seed_contract=seed)
    source.get_samples(1)
    source.commit()
    state = source.state_dict()
    expected = source.get_samples(1)[0].representations[WFM_CONDITIONING_KEY]
    restored = WFMDataEnv(
        NFTGroupedPromptImageDataLoader(str(path), **kwargs), modality="image", ranks_per_group=1, seed_contract=seed
    )
    restored.load_state_dict(state)
    actual = restored.get_samples(1)[0].representations[WFM_CONDITIONING_KEY]
    assert actual.prompt == expected.prompt and actual.template_identity == expected.template_identity
    torch.testing.assert_close(actual.model_batch["images"][0][0], expected.model_batch["images"][0][0])
    repeated = repeat_conditioning_batch(actual, 6)
    assert len(repeated["images"]) == 6
    assert "conditioning_fps" not in repeated
    with pytest.raises(ValueError, match="SHA-256 differs"):
        NFTGroupedPromptImageDataLoader(str(path), **{**kwargs, "expected_sha256": "0" * 64})
