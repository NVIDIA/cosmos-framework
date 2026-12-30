# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline CPU qualification of the HF dense Qwen3-VL forward adaptation (one vision call per forward)."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

transformers = pytest.importorskip("transformers")
from packaging.version import Version
from transformers import AutoModelForImageTextToText, Qwen3VLConfig

from cosmos_framework.posttrain.model.hf import HFModel, mm_token_type_ids

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_TRANSFORMERS_5 = Version(transformers.__version__).major >= 5
_requires_transformers_5 = pytest.mark.skipif(
    not _TRANSFORMERS_5, reason="the posttrain adapter targets Transformers 5"
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield
    torch.set_num_threads(threads)


@pytest.fixture
def config() -> Qwen3VLConfig:
    # The checkpoint-style `rope_scaling` spelling loads on Transformers 4.57 and 5. DeepStack taps both
    # vision blocks, so its mergers and decoder injection run on every forward.
    return Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            rope_theta=10000.0,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True},
        ),
        vision_config=dict(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )


def _batch(config: Qwen3VLConfig, modality: str) -> dict[str, torch.Tensor]:
    """Row 0 carries the media, row 1 is text only; right padded like the HF VLM packer."""
    vision = config.vision_config
    merge = vision.spatial_merge_size
    patch_width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    ids = [1, 2]
    batch: dict[str, torch.Tensor] = {}
    if modality in ("image", "both"):
        # Two images of different sizes (4 and 1 merged tokens) exercise the per-media split.
        grids = [[1, 2 * merge, 2 * merge], [1, merge, merge]]
        for _, h, w in grids:
            ids.extend([config.vision_start_token_id, *[config.image_token_id] * (h * w // merge**2)])
            ids.append(config.vision_end_token_id)
        patches = sum(t * h * w for t, h, w in grids)
        batch["pixel_values"] = torch.randn(patches, patch_width)  # [patches,patch_width]
        batch["image_grid_thw"] = torch.tensor(grids)  # [images,THW]
    if modality in ("video", "both"):
        # Two temporally distinct frames, one merged token each.
        frames = 2
        for _ in range(frames):
            ids.extend([config.vision_start_token_id, config.video_token_id, config.vision_end_token_id])
        batch["pixel_values_videos"] = torch.randn(frames * merge**2, patch_width)  # [patches,patch_width]
        batch["video_grid_thw"] = torch.tensor([[frames, merge, merge]])  # [videos,THW]
    ids.extend([3, 4, 5])
    text_row = [6, 7, 8, 9]
    length = max(len(ids), len(text_row)) + 1  # at least one pad on every row
    rows = (ids, text_row)
    batch["input_ids"] = torch.tensor([row + [0] * (length - len(row)) for row in rows])  # [B,L]
    batch["attention_mask"] = torch.tensor([[1] * len(row) + [0] * (length - len(row)) for row in rows])  # [B,L]
    return batch


def _with_token_types(config: Qwen3VLConfig, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Transformers 5 M-RoPE reads the processor's modality ids beside the token ids."""
    types = mm_token_type_ids(batch["input_ids"], config.image_token_id, config.video_token_id)  # [B,L]
    return {**batch, "mm_token_type_ids": types}


@_requires_transformers_5
@pytest.mark.parametrize("modality", ["text", "both"])
def test_single_vision_call_matches_upstream(config: Qwen3VLConfig, modality: str) -> None:
    from cosmos_framework.posttrain.model.qwen3_vl_hf import patch_qwen3_vl_forward

    source = AutoModelForImageTextToText.from_config(config, attn_implementation="eager", dtype=torch.float32).train()
    adapted = copy.deepcopy(source)
    patch_qwen3_vl_forward(adapted.model)

    tower_calls = {"source": 0, "adapted": 0}
    decoder_inputs: dict[str, Any] = {}

    def count(name: str) -> Any:
        def hook(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            tower_calls[name] += 1

        return hook

    def capture(module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        decoder_inputs.update(kwargs)

    handles = [
        source.model.visual.register_forward_pre_hook(count("source")),
        adapted.model.visual.register_forward_pre_hook(count("adapted")),
        adapted.model.language_model.register_forward_pre_hook(capture, with_kwargs=True),
    ]
    batch = _with_token_types(config, _batch(config, modality))
    batch = {key: value.requires_grad_(value.is_floating_point()) for key, value in batch.items()}
    source_batch = {
        key: value.detach().clone().requires_grad_(value.is_floating_point()) for key, value in batch.items()
    }
    expected = source(**source_batch, use_cache=False)
    actual = adapted(**batch, use_cache=False)
    # A single modality runs upstream's exact ops, so logits and gradients must match bit for bit. Only
    # image+video differs: one merged tower call instead of upstream's two (same per-media attention,
    # different matmul shapes).
    exact = modality != "both"
    tolerance = 0.0 if exact else 1e-6
    torch.testing.assert_close(actual.logits, expected.logits, rtol=tolerance, atol=tolerance)
    actual.logits.float().square().mean().backward()
    expected.logits.float().square().mean().backward()
    for handle in handles:
        handle.remove()

    # Upstream's call count varies with the batch's modalities; FSDP needs it constant across ranks.
    assert tower_calls == {"source": {"text": 0, "image": 1, "video": 1, "both": 2}[modality], "adapted": 1}
    deepstack = decoder_inputs["deepstack_visual_embeds"]
    visual_tokens = int(decoder_inputs["visual_pos_masks"].sum())
    expected_tokens = int(
        sum((batch["input_ids"] == token).sum() for token in (config.image_token_id, config.video_token_id))
    )
    assert visual_tokens == expected_tokens
    assert len(deepstack) == len(config.vision_config.deepstack_visual_indexes)
    assert all(tuple(features.shape) == (visual_tokens, config.text_config.hidden_size) for features in deepstack)

    for key, value in batch.items():
        if value.is_floating_point():
            assert value.grad is not None and source_batch[key].grad is not None
            rtol, atol = (0.0, 0.0) if exact else (2e-2, 1e-5)
            torch.testing.assert_close(value.grad, source_batch[key].grad, rtol=rtol, atol=atol, msg=key)
    for (name, param), (expected_name, expected_param) in zip(adapted.named_parameters(), source.named_parameters()):
        assert name == expected_name
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        if expected_param.grad is None:
            # Only a text-only batch leaves the upstream tower out of the graph; the dummy keeps it in.
            assert name.startswith("model.visual.") and modality == "text", name
            assert torch.count_nonzero(param.grad) == 0, name
        else:
            tolerance = 0.0 if exact else 1e-5
            torch.testing.assert_close(param.grad, expected_param.grad, rtol=tolerance, atol=tolerance, msg=name)
            if name.startswith("model.visual.deepstack_merger_list."):
                assert torch.count_nonzero(param.grad) > 0, name


def test_hf_model_dispatches_the_patch_for_the_installed_transformers(config: Qwen3VLConfig, tmp_path: Path) -> None:
    """Transformers 5 gets the posttrain adapter, 4.x keeps the framework's; both score like upstream."""
    if _TRANSFORMERS_5:
        expected_module = "cosmos_framework.posttrain.model.qwen3_vl_hf"
    else:
        expected_module = "cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward"
        try:
            __import__(expected_module)
        except ImportError as exc:
            pytest.skip(f"the framework's Transformers 4 patch is not importable here: {exc!r}")
    source = AutoModelForImageTextToText.from_config(config, attn_implementation="eager", dtype=torch.float32)
    source.save_pretrained(tmp_path)

    model = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
    assert model.net.model.forward.__func__.__module__ == expected_module
    model.setup(None)
    batch = _batch(config, "image")
    # The packer's batch carries no modality ids; Transformers 5 gets them from `prepare_policy_batch`.
    prepared = model.prepare_policy_batch(batch)
    assert ("mm_token_type_ids" in prepared) == _TRANSFORMERS_5
    expected_batch = _with_token_types(config, batch) if _TRANSFORMERS_5 else batch
    with torch.no_grad():
        actual = model.forward_policy_batch(prepared).logits
        expected = source(**expected_batch, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
