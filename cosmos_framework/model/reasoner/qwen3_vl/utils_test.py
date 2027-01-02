# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native Qwen3-VL causal-mask helpers."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.reasoner.qwen3_vl.utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)


def _additive_mask(lengths: tuple[int, ...], length: int, dtype: torch.dtype, window: int | None) -> torch.Tensor:
    """0 where key ``k`` is visible from query ``q`` of a row with ``size`` valid tokens, else ``finfo.min``."""
    minimum = torch.finfo(dtype).min

    def visible(query: int, key: int, size: int) -> bool:
        return key <= query and key < size and (window is None or key > query - window)

    return torch.tensor(
        [
            [[[0.0 if visible(query, key, size) else minimum for key in range(length)] for query in range(length)]]
            for size in lengths
        ],
        dtype=dtype,
    )  # [B,1,T,T]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mask_dtype", [torch.int64, torch.bool], ids=["int64", "bool"])
def test_eager_masks_apply_a_right_padded_attention_mask(mask_dtype: torch.dtype) -> None:
    lengths, length = (3, 5), 5
    attention_mask = torch.tensor([[1] * size + [0] * (length - size) for size in lengths], dtype=mask_dtype)  # [B,T]
    input_embeds = torch.zeros(len(lengths), length, 4, dtype=torch.bfloat16)  # [B,T,D]
    cache_position = torch.arange(length)  # [T]
    config = SimpleNamespace(_attn_implementation="eager", sliding_window=2)

    causal = create_causal_mask(config, input_embeds, attention_mask, cache_position, None)  # [B,1,T,T]
    sliding = create_sliding_window_causal_mask(config, input_embeds, attention_mask, cache_position, None)

    torch.testing.assert_close(causal, _additive_mask(lengths, length, input_embeds.dtype, None), rtol=0, atol=0)
    torch.testing.assert_close(sliding, _additive_mask(lengths, length, input_embeds.dtype, 2), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("shape", "positions"),
    [((2, 6, 4), [(0, 1), (0, 4), (1, 0), (1, 5)]), ((7, 3), [(1,), (2,), (6,)]), ((2, 3, 4), [])],
    ids=["batched", "packed", "no-rows"],
)
def test_insert_placeholder_rows_equals_masked_scatter(
    shape: tuple[int, ...], positions: list[tuple[int, ...]]
) -> None:
    from cosmos_framework.model.reasoner.qwen3_vl.utils import insert_placeholder_rows

    generator = torch.Generator().manual_seed(0)
    token_mask = torch.zeros(shape[:-1], dtype=torch.bool)
    for position in positions:
        token_mask[position] = True
    base = torch.randn(shape, generator=generator, dtype=torch.float64)
    rows = torch.randn(len(positions), shape[-1], generator=generator, dtype=torch.float64)
    upstream = torch.randn(shape, generator=generator, dtype=torch.float64)
    results = []
    for insert in (
        lambda e, r: e.masked_scatter(token_mask.unsqueeze(-1).expand_as(e), r),
        lambda e, r: insert_placeholder_rows(e, token_mask, r),
    ):
        embeds, source = base.clone().requires_grad_(True), rows.clone().requires_grad_(True)
        merged = insert(embeds, source)
        (merged * upstream).sum().backward()
        results.append((merged.detach(), embeds.grad, source.grad))
    for expected, actual in zip(*results):
        assert torch.equal(expected, actual)


@pytest.mark.L0
@pytest.mark.CPU
def test_insert_placeholder_rows_keeps_only_the_positions_for_backward() -> None:
    """The feature rows are not saved for backward, so they can be freed before the decoder's backward."""
    from cosmos_framework.model.reasoner.qwen3_vl.utils import insert_placeholder_rows

    token_mask = torch.tensor([[False, True, False, True, True, False]])
    embeds = torch.zeros(1, 6, 4, requires_grad=True)
    rows = torch.ones(3, 4, requires_grad=True)
    saved_shapes: list[tuple[int, ...]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        insert_placeholder_rows(embeds, token_mask, rows)
    assert saved_shapes == [(3,)]


@pytest.mark.L0
@pytest.mark.CPU
def test_insert_placeholder_rows_rejects_a_count_mismatch() -> None:
    from cosmos_framework.model.reasoner.qwen3_vl.utils import insert_placeholder_rows

    # In training (gradients enabled) the count is checked on the device.
    with pytest.raises(RuntimeError, match="do not match"):
        insert_placeholder_rows(torch.zeros(1, 4, 2), torch.tensor([[True, False, True, False]]), torch.ones(1, 2))


@pytest.mark.L0
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("modality", ["image", "video"])
def test_a_malformed_inference_request_is_recoverable(device: str, modality: str) -> None:
    """Without gradients a feature/placeholder mismatch raises ValueError on the host, and the worker (including
    its CUDA context) still serves the next, valid request."""
    from cosmos_framework.model.reasoner.qwen3_vl.utils import (
        get_placeholder_mask,
        insert_placeholder_rows,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    model = SimpleNamespace(config=SimpleNamespace(image_token_id=7, video_token_id=8))
    token = 7 if modality == "image" else 8
    embeds = torch.zeros(1, 4, 2, device=device)
    features = torch.ones(1, 2, device=device)

    def features_for(ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {f"{modality}_features": features}

    with torch.no_grad():
        malformed = torch.tensor([[1, 2, 3, 4]], device=device)  # one feature row, no placeholder
        with pytest.raises(ValueError, match="do not match: tokens: 0, features 1"):
            get_placeholder_mask(model, malformed, embeds, **features_for(malformed))
        with pytest.raises(ValueError, match="do not match: tokens: 0, features 1"):
            insert_placeholder_rows(embeds, malformed == token, features)
        valid = torch.tensor([[1, token, 3, 4]], device=device)
        image_mask, video_mask = get_placeholder_mask(model, valid, embeds, **features_for(valid))
        mask = image_mask if modality == "image" else video_mask
        merged = insert_placeholder_rows(embeds, mask[..., 0], features)
    assert merged[0, 1].tolist() == [1.0, 1.0] and merged.sum().item() == 2.0
