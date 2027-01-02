# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The one-vision-call forward installer on the framework-native backbones.

The forward's numerics against the stock Transformers 4.57 forward are covered through
``runtime/manifests/reasoner_patches.patch_qwen3_vl_forward`` in ``model/reasoner/adapters_test.py``.
"""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from cosmos_framework.model.reasoner.qwen3_vl import single_vision_forward
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import Qwen3VLModel
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import Qwen3VLMoeModel


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model_cls", [Qwen3VLModel, Qwen3VLMoeModel], ids=["dense", "moe"])
def test_install_binds_the_single_vision_forward_on_native_backbones(model_cls: type[torch.nn.Module]) -> None:
    """Native backbones take the forward whatever Transformers is installed; the Transformers-only mode refuses them."""
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)

    with pytest.raises(ValueError, match="monkey patch"):
        single_vision_forward.install_single_vision_forward(model, allow_native=False)
    assert "forward" not in vars(model)

    single_vision_forward.install_single_vision_forward(model)

    bound = model.forward
    assert bound.__self__ is model
    assert bound.__func__.__module__ == single_vision_forward.__name__


@pytest.mark.L0
@pytest.mark.CPU
def test_span_local_frame_plan_keeps_whole_frames_holding_a_span_token() -> None:
    """A token of a rank's span selects its whole frame: patch rows, token rows and a grid counting the kept frames."""
    # Media 0: 2 frames of 2x4 patches (2 tokens each); media 1: 1 frame of 4x4 (4 tokens); media 2: 3 frames of 2x2.
    grid_thw = torch.tensor([[2, 2, 4], [1, 4, 4], [3, 2, 2]])  # [N_media,3]
    # Rank 0's span holds token 3 (second frame of media 0) and token 10 (last frame of media 2).
    positions = torch.tensor([3 if i == 3 else 10 if i == 10 else 100 + i for i in range(2 * 2 + 4 + 3)])

    frame_patches, frame_tokens = single_vision_forward.frame_layout(grid_thw, 2)  # [N_frame], [N_frame]
    assert frame_patches.tolist() == [8, 8, 16, 4, 4, 4] and frame_tokens.tolist() == [2, 2, 4, 1, 1, 1]
    num_tokens = positions.shape[0]
    plan = single_vision_forward.plan_cp_vision_frames(
        grid_thw, positions, 100, 2, frame_patches, frame_tokens, None
    )  # [2,N_frame]
    assert plan.tolist() == [[False, True, False, False, False, True], [True, True, True, True, True, False]]
    patch_selected, token_selected, selected_grid_thw = single_vision_forward.select_frame_mask(
        grid_thw, plan[0], frame_patches, frame_tokens, num_tokens, 4 * num_tokens
    )

    assert selected_grid_thw.tolist() == [[1, 2, 4], [1, 2, 2]]
    assert token_selected.nonzero().flatten().tolist() == [2, 3, 10]
    assert patch_selected.nonzero().flatten().tolist() == [*range(8, 16), *range(40, 44)]

    nothing = single_vision_forward.select_frame_mask(
        grid_thw, torch.zeros(6, dtype=torch.bool), frame_patches, frame_tokens, num_tokens, 4 * num_tokens
    )
    assert not nothing[0].any() and not nothing[1].any() and nothing[2].shape == (0, 3)
    with pytest.raises(ValueError, match="visual tokens"):
        single_vision_forward.plan_cp_vision_frames(grid_thw, positions[:-1], 100, 2, frame_patches, frame_tokens, None)


def _tiny_vision_model(image_token: int, video_token: int) -> Qwen3VLModel:
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
        ),
        image_token_id=image_token,
        video_token_id=video_token,
    )
    torch.manual_seed(0)
    model = Qwen3VLModel(config).eval()
    single_vision_forward.install_single_vision_forward(model)
    return model


@pytest.mark.L0
@pytest.mark.CPU
def test_span_local_vision_matches_the_full_encode_inside_each_span(monkeypatch: pytest.MonkeyPatch) -> None:
    """Span-local encoding reproduces the full encode's fused rows, DeepStack rows and vision gradients per span."""
    image_token, video_token = 60, 61
    model = _tiny_vision_model(image_token, video_token)
    decoder_kwargs: dict[str, Any] = {}

    def record_decoder_inputs(inputs_embeds: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        """Stands in for the decoder forward: returns the fused embeddings and keeps the DeepStack inputs."""
        decoder_kwargs.update(kwargs)
        return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=None)

    model.language_model.forward = record_decoder_inputs

    # One row of 64 tokens in 4 spans of 16. Image 0 (4 tokens) lies in span 0; a 3-frame video (6 tokens each)
    # crosses the boundary between spans 0 and 1 inside its second frame; image 1 (8 tokens) crosses the boundary
    # between spans 1 and 2; span 3 holds no visual token.
    image_grid_thw = torch.tensor([[1, 4, 4], [1, 4, 8]])  # [N_image,3]
    video_grid_thw = torch.tensor([[3, 4, 6]])  # [N_video,3]
    tokens = [1, 2] + [image_token] * 4 + [3] + [video_token] * 18 + [4] + [image_token] * 8
    tokens += list(range(5, 5 + 64 - len(tokens)))
    input_ids = torch.tensor([tokens])  # [1,N]
    patch_dim = 3 * 2 * 2 * 2
    inputs = dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=torch.randn(int(image_grid_thw.prod(-1).sum()), patch_dim),  # [N_image_patch,D]
        pixel_values_videos=torch.randn(int(video_grid_thw.prod(-1).sum()), patch_dim),  # [N_video_patch,D]
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
    )
    visual_positions = ((input_ids[0] == image_token) | (input_ids[0] == video_token)).nonzero().flatten()
    weights = torch.randn(1, 64, 32)  # [1,N,C]
    encoded_patches: list[int] = []
    model.visual.register_forward_pre_hook(lambda module, args: encoded_patches.append(args[0].shape[0]))

    def run(span: slice) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad()
        fused = model(**inputs).last_hidden_state  # [1,N,C]
        (deepstack,) = decoder_kwargs["deepstack_visual_embeds"]  # [N_visual,C]
        in_span = (visual_positions >= span.start) & (visual_positions < span.stop)
        ((fused[:, span] * weights[:, span]).sum() + deepstack[in_span].sum()).backward()
        grads = {name: param.grad.clone() for name, param in model.visual.named_parameters()}
        return fused[:, span].detach(), deepstack[in_span].detach(), grads

    spans = [slice(start, start + 16) for start in range(0, 64, 16)]
    expected = [run(span) for span in spans]
    assert encoded_patches == [48 + 72] * 4

    encoded_patches.clear()
    model._cosmos_cp_local_vision_group = object()
    for span, (expected_fused, expected_deepstack, expected_grads) in zip(spans, expected, strict=True):
        monkeypatch.setattr(
            single_vision_forward, "local_token_span", lambda length, group, span=span: (span.start, 16)
        )
        fused, deepstack, grads = run(span)
        torch.testing.assert_close(fused, expected_fused, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(deepstack, expected_deepstack, atol=1e-6, rtol=1e-5)
        assert grads.keys() == expected_grads.keys()
        for name, grad in grads.items():
            torch.testing.assert_close(grad, expected_grads[name], atol=1e-6, rtol=1e-4, msg=name)
    # Span 0: image 0 and two video frames; span 1: two video frames and image 1; span 2: image 1;
    # span 3: the dummy 16x16 image that keeps the tower in the graph.
    assert encoded_patches == [16 + 48, 48 + 32, 32, 256]

    full_inputs = dict(inputs)
    # Frame order is two images followed by three video frames. Both spans need the boundary frames.
    plan = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 0, 1, 1], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    image_rows = [slice(0, 16), slice(16, 48), slice(16, 48), slice(0, 0)]
    video_rows = [slice(0, 48), slice(24, 72), slice(0, 0), slice(0, 0)]

    # The offline-pack loader hands each rank only the patch rows of its own span, with the frame plan it used.
    encoded_patches.clear()
    for cp_rank, (span, (expected_fused, expected_deepstack, expected_grads)) in enumerate(
        zip(spans, expected, strict=True)
    ):
        monkeypatch.setattr(
            single_vision_forward, "local_token_span", lambda length, group, span=span: (span.start, 16)
        )
        inputs.update(full_inputs)
        rows = full_inputs["pixel_values"][image_rows[cp_rank]]
        video = full_inputs["pixel_values_videos"][video_rows[cp_rank]]
        inputs.update(pixel_values=rows, pixel_values_videos=video, cp_vision_frame_plan=plan)
        assert inputs["cp_vision_frame_plan"].shape == (4, 5)
        fused, deepstack, grads = run(span)
        torch.testing.assert_close(fused, expected_fused, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(deepstack, expected_deepstack, atol=1e-6, rtol=1e-5)
        for name, grad in grads.items():
            torch.testing.assert_close(grad, expected_grads[name], atol=1e-6, rtol=1e-4, msg=name)
    assert encoded_patches == [16 + 48, 48 + 32, 32, 256]

    monkeypatch.setattr(single_vision_forward, "local_token_span", lambda length, group: (0, 16))
    inputs.update(full_inputs)
    inputs.update(
        pixel_values=full_inputs["pixel_values"][image_rows[0]],
        pixel_values_videos=full_inputs["pixel_values_videos"][video_rows[0]],
    )
    inputs.pop("cp_vision_frame_plan")
    # Without the loader's plan the pixels must be complete: cropped rows are rejected, not inferred from their count.
    with pytest.raises(ValueError, match="complete grids"):
        model(**inputs)
    # With the plan, the pixel rows must be exactly this rank's frames of it.
    inputs.update(full_inputs, cp_vision_frame_plan=plan)
    with pytest.raises(ValueError, match="patch rows"):
        model(**inputs)
    # A plan that leaves out a frame with a visual token of this rank's span is rejected.
    inputs.update(cp_vision_frame_plan=torch.zeros_like(plan))
    with pytest.raises(ValueError, match="misses frames"):
        model(**inputs)
    # Loader-selected pixels need span-local CP vision.
    del model._cosmos_cp_local_vision_group
    with pytest.raises(ValueError, match="requires span-local"):
        model(**inputs)


def _check_dummy_vision_fsdp(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=90))
    try:
        model = _tiny_vision_model(60, 61)
        ids = torch.tensor([[1, 60, 60, 60, 60, 2, 3, 4, 5, 6, 7, 8]])
        pixels = torch.randn(16, 24)
        grid = torch.tensor([[1, 4, 4]])
        weights = torch.randn(1, 12, 32)
        patches: list[int] = []
        deep: list[torch.Tensor] = []

        def record(inputs_embeds: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            # Exercise DeepStack parameters too, including the empty local selection.
            deep.append(kwargs["deepstack_visual_embeds"][0])
            return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=None)

        setattr(model.language_model, "forward", record)
        model.visual.register_forward_pre_hook(lambda module, args: patches.append(args[0].shape[0]))

        def backward(span: slice, scale: int) -> None:
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pixels, image_grid_thw=grid)
            visual = deep.pop()
            loss = (output.last_hidden_state[:, span] * weights[:, span]).sum()
            (scale * (loss + (visual.sum() if span.start == 0 else visual.sum() * 0))).backward()

        backward(slice(0, 12), 1)
        expected: dict[str, torch.Tensor] = {}
        for name, param in model.visual.named_parameters():
            assert param.grad is not None
            expected[name] = param.grad.clone()
        model.zero_grad(set_to_none=True)
        fully_shard(model.visual, mesh=init_device_mesh("cpu", (2,)))
        setattr(model, "_cosmos_cp_local_vision_group", dist.group.WORLD)
        # FSDP averages the two local objectives.
        backward(slice(rank * 6, rank * 6 + 6), 2)
        assert patches == [16, 16 if rank == 0 else 256]
        for name, param in model.visual.named_parameters():
            assert isinstance(param.grad, DTensor)
            torch.testing.assert_close(param.grad.full_tensor(), expected[name], atol=1e-6, rtol=1e-4, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_dummy_vision_fsdp_matches_full_encode(tmp_path: Path) -> None:
    mp.spawn(_check_dummy_vision_fsdp, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
