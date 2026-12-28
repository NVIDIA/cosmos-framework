# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import transformers
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLVisionModel
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock

from cosmos_framework.model.attention import hf_attention_cosmos as hf_attention_cosmos_module
from cosmos_framework.runtime.manifests.reasoner_patches import (
    _EXPECTED_TRANSFORMERS_VERSION_PREFIX,
    patch_qwen3_vl_forward,
    patch_qwen3_vl_moe_grouped_mm_experts,
    patch_qwen3_vl_vision_varlen_attention,
)

IMAGE_TOKEN_ID = 60
VIDEO_TOKEN_ID = 61
VISION_START_TOKEN_ID = 62
VISION_END_TOKEN_ID = 63

pytestmark = pytest.mark.skipif(
    not transformers.__version__.startswith(_EXPECTED_TRANSFORMERS_VERSION_PREFIX),
    reason=f"Qwen3-VL monkey patch is pinned to transformers {_EXPECTED_TRANSFORMERS_VERSION_PREFIX}*",
)


@dataclass(frozen=True)
class MonkeyPatchCase:
    name: str
    input_ids: list[list[int]]
    image_grid_thw: list[list[int]] | None = None
    video_grid_thw: list[list[int]] | None = None


def _tiny_qwen3_vl_config(vision_depth: int = 1) -> Qwen3VLConfig:
    text_config: dict[str, object] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "use_cache": False,
        "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
    }
    vision_config: dict[str, object] = {
        "depth": vision_depth,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 4,
        "patch_size": 2,
        "temporal_patch_size": 1,
        "spatial_merge_size": 1,
        "out_hidden_size": 32,
        "num_position_embeddings": 16,
        "deepstack_visual_indexes": [0],
    }
    return Qwen3VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        vision_end_token_id=VISION_END_TOKEN_ID,
    )


def _random_grid_thw(seed: int, count: int, *, random_temporal: bool) -> list[list[int]]:
    rng = random.Random(seed)
    grids: list[list[int]] = []
    for _ in range(count):
        temporal = rng.randint(1, 2) if random_temporal else 1
        height = rng.randint(2, 4)
        width = rng.randint(2, 4)
        if [temporal, height, width] == [1, 2, 2]:
            width = 3
        grids.append([temporal, height, width])
    return grids


def _media_segment(token_id: int, placeholder_count: int) -> list[int]:
    return [VISION_START_TOKEN_ID] + [token_id] * placeholder_count + [VISION_END_TOKEN_ID]


def _image_segment(grid_thw: list[int]) -> list[int]:
    placeholder_count = grid_thw[0] * grid_thw[1] * grid_thw[2]
    return _media_segment(IMAGE_TOKEN_ID, placeholder_count)


def _video_segments(grid_thw: list[int]) -> list[int]:
    frame_placeholder_count = grid_thw[1] * grid_thw[2]
    segments: list[int] = []
    for _ in range(grid_thw[0]):
        segments.extend(_media_segment(VIDEO_TOKEN_ID, frame_placeholder_count))
    return segments


def _media_tensor(
    grid_thw: list[list[int]], feature_dim: int, scale: float, offset: float
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = torch.tensor(grid_thw, dtype=torch.long)  # [N_media,3]
    patch_counts = grid.prod(-1)  # [N_media]
    num_patches = int(patch_counts.sum().item())
    values = torch.arange(num_patches * feature_dim, dtype=torch.float32)  # [N_patch*D]
    pixel_values = values.view(num_patches, feature_dim)  # [N_patch,D]
    pixel_values = pixel_values / scale + offset  # [N_patch,D]
    return grid, pixel_values


def _inputs_for_case(config: Qwen3VLConfig, case: MonkeyPatchCase) -> dict[str, torch.Tensor | bool]:
    max_length = max(len(row) for row in case.input_ids)
    padded_input_ids = [row + [0] * (max_length - len(row)) for row in case.input_ids]
    attention_mask_rows = [[1] * len(row) + [0] * (max_length - len(row)) for row in case.input_ids]
    input_ids = torch.tensor(padded_input_ids, dtype=torch.long)  # [B,N_token]
    attention_mask = torch.tensor(attention_mask_rows, dtype=torch.long)  # [B,N_token]
    inputs: dict[str, torch.Tensor | bool] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    feature_dim = config.vision_config.temporal_patch_size * config.vision_config.patch_size**2
    feature_dim *= config.vision_config.in_channels

    if case.image_grid_thw is not None:
        image_grid_thw, pixel_values = _media_tensor(  # image_grid_thw: [N_image,3], pixel_values: [N_image_patch,D]
            case.image_grid_thw, feature_dim, scale=100.0, offset=0.0
        )
        inputs["image_grid_thw"] = image_grid_thw
        inputs["pixel_values"] = pixel_values

    if case.video_grid_thw is not None:
        video_grid_thw, pixel_values_videos = (
            _media_tensor(  # video_grid_thw: [N_video,3], pixel_values_videos: [N_video_patch,D]
                case.video_grid_thw, feature_dim, scale=200.0, offset=1.0
            )
        )
        inputs["video_grid_thw"] = video_grid_thw
        inputs["pixel_values_videos"] = pixel_values_videos

    return inputs


SINGLE_IMAGE_GRID_THW = _random_grid_thw(seed=1, count=1, random_temporal=False)
MULTI_IMAGE_GRID_THW = _random_grid_thw(seed=6, count=2, random_temporal=False)
SINGLE_VIDEO_GRID_THW = _random_grid_thw(seed=3, count=1, random_temporal=True)
MULTI_VIDEO_GRID_THW = _random_grid_thw(seed=4, count=2, random_temporal=True)
MIXED_SAMPLE_IMAGE_GRID_THW = _random_grid_thw(seed=5, count=1, random_temporal=False)
MIXED_SAMPLE_VIDEO_GRID_THW = _random_grid_thw(seed=6, count=1, random_temporal=True)
MIXED_BATCH_IMAGE_GRID_THW = _random_grid_thw(seed=7, count=1, random_temporal=False)
MIXED_BATCH_VIDEO_GRID_THW = _random_grid_thw(seed=8, count=1, random_temporal=True)

MONKEY_PATCH_CASES: tuple[MonkeyPatchCase, ...] = (
    MonkeyPatchCase(
        name="multi_text",
        input_ids=[
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
        ],
    ),
    MonkeyPatchCase(
        name="single_image",
        input_ids=[[1] + _image_segment(SINGLE_IMAGE_GRID_THW[0]) + [2, 3]],
        image_grid_thw=SINGLE_IMAGE_GRID_THW,
    ),
    MonkeyPatchCase(
        name="multi_image",
        input_ids=[[1] + _image_segment(MULTI_IMAGE_GRID_THW[0]) + [2] + _image_segment(MULTI_IMAGE_GRID_THW[1]) + [3]],
        image_grid_thw=MULTI_IMAGE_GRID_THW,
    ),
    MonkeyPatchCase(
        name="single_video",
        input_ids=[[1] + _video_segments(SINGLE_VIDEO_GRID_THW[0]) + [2, 3]],
        video_grid_thw=SINGLE_VIDEO_GRID_THW,
    ),
    MonkeyPatchCase(
        name="multi_video",
        input_ids=[
            [1] + _video_segments(MULTI_VIDEO_GRID_THW[0]) + [2] + _video_segments(MULTI_VIDEO_GRID_THW[1]) + [3]
        ],
        video_grid_thw=MULTI_VIDEO_GRID_THW,
    ),
    MonkeyPatchCase(
        name="mixed_image_video_single_sample",
        input_ids=[
            [1]
            + _image_segment(MIXED_SAMPLE_IMAGE_GRID_THW[0])
            + [2]
            + _video_segments(MIXED_SAMPLE_VIDEO_GRID_THW[0])
            + [3]
        ],
        image_grid_thw=MIXED_SAMPLE_IMAGE_GRID_THW,
        video_grid_thw=MIXED_SAMPLE_VIDEO_GRID_THW,
    ),
    MonkeyPatchCase(
        name="mixed_image_video_batch",
        input_ids=[
            [1] + _image_segment(MIXED_BATCH_IMAGE_GRID_THW[0]) + [2, 3],
            [4] + _video_segments(MIXED_BATCH_VIDEO_GRID_THW[0]) + [5, 6],
        ],
        image_grid_thw=MIXED_BATCH_IMAGE_GRID_THW,
        video_grid_thw=MIXED_BATCH_VIDEO_GRID_THW,
    ),
)


@pytest.mark.L0
@pytest.mark.parametrize("case", MONKEY_PATCH_CASES, ids=[case.name for case in MONKEY_PATCH_CASES])
def test_qwen3_vl_monkey_patch_matches_original_forward(case: MonkeyPatchCase) -> None:
    config = _tiny_qwen3_vl_config()
    torch.manual_seed(123)
    original_model = Qwen3VLModel(config)
    patched_model = Qwen3VLModel(config)
    patched_model.load_state_dict(original_model.state_dict())
    original_model.eval()
    patched_model.eval()
    patch_qwen3_vl_forward(patched_model)

    inputs = _inputs_for_case(config, case)
    with torch.no_grad():
        original_output = original_model(**inputs)
        patched_output = patched_model(**inputs)

    original_hidden_state = original_output.last_hidden_state  # [B,N_token,D]
    patched_hidden_state = patched_output.last_hidden_state  # [B,N_token,D]
    original_rope_deltas = original_output.rope_deltas  # [B,1]
    patched_rope_deltas = patched_output.rope_deltas  # [B,1]
    torch.testing.assert_close(patched_hidden_state, original_hidden_state, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(patched_rope_deltas, original_rope_deltas)


# custom_collate rounds every row up to a multiple of 16 for FP8 and pads on the RIGHT:
# input_ids with pad_token_id, attention_mask with zeros, labels with ignore_index.
FP8_PAD_MULTIPLE = 16
PAD_TOKEN_ID = 0
# 6 image placeholders (spatial_merge_size is 1 in the tiny config) put the row at 11 tokens,
# so the FP8 rounding leaves 5 trailing pads — the non-multiple-of-16 content length that a
# batch of one always produces and that the cases above never exercise.
PADDED_IMAGE_GRID_THW = [[1, 2, 3]]
PADDED_IMAGE_CASE = MonkeyPatchCase(
    name="single_image_padded_for_fp8",
    input_ids=[[1] + _image_segment(PADDED_IMAGE_GRID_THW[0]) + [2, 3]],
    image_grid_thw=PADDED_IMAGE_GRID_THW,
)


def _padded_inputs_for_case(config: Qwen3VLConfig, case: MonkeyPatchCase) -> tuple[dict[str, torch.Tensor | bool], int]:
    """``_inputs_for_case`` grown out to a multiple of 16 the way ``custom_collate`` does.

    Returns the inputs and their padded row length.
    """
    inputs = _inputs_for_case(config, case)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    assert isinstance(input_ids, torch.Tensor) and isinstance(attention_mask, torch.Tensor)
    length = input_ids.shape[1]
    padded_length = (length + FP8_PAD_MULTIPLE - 1) // FP8_PAD_MULTIPLE * FP8_PAD_MULTIPLE
    pad_width = padded_length - length
    inputs["input_ids"] = nn.functional.pad(input_ids, (0, pad_width), value=PAD_TOKEN_ID)  # [B,N_padded]
    inputs["attention_mask"] = nn.functional.pad(attention_mask, (0, pad_width), value=0)  # [B,N_padded]
    return inputs, padded_length


@pytest.mark.L0
@pytest.mark.CPU
def test_get_rope_index_positions_survive_dropping_the_padding_mask() -> None:
    """``VLMModel.training_step`` drops attention_mask, so the backbone's own ``get_rope_index``
    scans the collate's trailing pads as though they were text.

    That is equivalent for every REAL token because the scan runs left to right and the collate
    pads on the right — which is the invariant that makes the drop safe, and the reason a switch
    to left-padding has to fail here rather than silently shift every position.
    """
    config = _tiny_qwen3_vl_config()
    model = Qwen3VLModel(config)

    tokens = PADDED_IMAGE_CASE.input_ids[0]
    content_length = len(tokens)
    padded_length = (content_length + FP8_PAD_MULTIPLE - 1) // FP8_PAD_MULTIPLE * FP8_PAD_MULTIPLE
    pad_length = padded_length - content_length
    assert content_length % FP8_PAD_MULTIPLE != 0, "the point of the case is an unaligned content length"
    input_ids = torch.tensor([tokens + [PAD_TOKEN_ID] * pad_length], dtype=torch.long)  # [B,N_padded]
    attention_mask = torch.tensor([[1] * content_length + [0] * pad_length], dtype=torch.long)  # [B,N_padded]
    image_grid_thw = torch.tensor(PADDED_IMAGE_GRID_THW, dtype=torch.long)  # [N_image,3]

    masked_positions, masked_deltas = model.get_rope_index(  # [3,B,N_padded], [B,1]
        input_ids, image_grid_thw, None, attention_mask=attention_mask
    )
    unmasked_positions, unmasked_deltas = model.get_rope_index(  # [3,B,N_padded], [B,1]
        input_ids, image_grid_thw, None, attention_mask=None
    )

    torch.testing.assert_close(unmasked_positions[..., :content_length], masked_positions[..., :content_length])
    # The pad slots are the only positions that move: with the mask they keep get_rope_index's
    # fill value, without it the scan carries on counting text through them.
    assert masked_positions[..., content_length:].unique().tolist() == [1]
    assert unmasked_positions[..., content_length:].min() > masked_positions[..., :content_length].max()
    # rope_deltas is the one output the mask genuinely changes, by exactly the pad count. Nothing
    # reads it in training: HFModel.forward forces use_cache=False, which keeps every forward on
    # the prefill branch that recomputes it.
    torch.testing.assert_close(unmasked_deltas - masked_deltas, torch.full_like(masked_deltas, pad_length))


@pytest.mark.L0
@pytest.mark.CPU
def test_patched_forward_is_unchanged_by_right_padding() -> None:
    """What ``VLMModel.training_step`` rests on: the collate rounding a row up to the next
    multiple of 16 must leave the real tokens alone, or the loss would depend on how far a
    batch happened to be padded.

    Holds because the padding goes on the RIGHT and the mask is forwarded: real tokens keep
    their positions and never attend to a pad. Left-padding would move every position.
    """
    config = _tiny_qwen3_vl_config()
    torch.manual_seed(123)
    model = Qwen3VLModel(config)
    model.eval()
    patch_qwen3_vl_forward(model)

    unpadded_inputs = _inputs_for_case(config, PADDED_IMAGE_CASE)
    padded_inputs, padded_length = _padded_inputs_for_case(config, PADDED_IMAGE_CASE)
    content_length = len(PADDED_IMAGE_CASE.input_ids[0])
    assert padded_length > content_length, "the case must actually carry padding"

    with torch.no_grad():
        unpadded_hidden_state = model(**unpadded_inputs).last_hidden_state  # [B,N_content,D]
        padded_hidden_state = model(**padded_inputs).last_hidden_state  # [B,N_padded,D]

    # Two different sequence lengths take different SDPA tilings, so the two agree to fp32
    # kernel noise rather than bit-exactly. A padding-side regression moves positions, not
    # last bits.
    torch.testing.assert_close(
        padded_hidden_state[:, :content_length],
        unpadded_hidden_state,
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_dropping_the_padding_mask_splits_the_row_at_every_vision_token() -> None:
    """Why ``VLMModel.training_step`` forwards ``attention_mask`` instead of dropping it.

    With no mask, HF's mask builder reads the position ids as a packed batch — any step other
    than +1 begins a new sequence (``masking_utils.find_packed_sequence_indices``) — and
    Qwen3-VL's mRoPE temporal ids stay flat across an image, so every vision token looks like
    a sequence start and attention is severed there. Real tokens, not just pads, come out
    different. The ``cosmos`` attention implementation is spared only because HF builds no
    mask at all for it, which is not something the sdpa/flash fallbacks can rely on.
    """
    from transformers.masking_utils import find_packed_sequence_indices

    config = _tiny_qwen3_vl_config()
    torch.manual_seed(123)
    model = Qwen3VLModel(config)
    model.eval()
    patch_qwen3_vl_forward(model)

    inputs, _ = _padded_inputs_for_case(config, PADDED_IMAGE_CASE)
    content_length = len(PADDED_IMAGE_CASE.input_ids[0])
    input_ids = inputs["input_ids"]
    image_grid_thw = inputs["image_grid_thw"]
    assert isinstance(input_ids, torch.Tensor) and isinstance(image_grid_thw, torch.Tensor)
    without_mask = {key: value for key, value in inputs.items() if key != "attention_mask"}

    # The temporal section is what the text model hands the mask builder as text_position_ids.
    positions, _ = model.get_rope_index(input_ids, image_grid_thw, None, attention_mask=None)  # [3,B,N_padded]
    sequence_ids = find_packed_sequence_indices(positions[0])  # [B,N_padded]
    assert sequence_ids[0, :content_length].unique().numel() > 1, (
        "the hazard this test guards is gone: HF no longer reads mRoPE ids as packed sequences"
    )

    with torch.no_grad():
        masked_hidden_state = model(**inputs).last_hidden_state  # [B,N_padded,D]
        unmasked_hidden_state = model(**without_mask).last_hidden_state  # [B,N_padded,D]

    assert not torch.allclose(
        unmasked_hidden_state[:, :content_length],
        masked_hidden_state[:, :content_length],
        atol=1e-4,
    ), "dropping the mask no longer changes real tokens; training_step may stop forwarding it"


def _tiny_qwen3_vl_moe_text_config() -> Qwen3VLMoeTextConfig:
    # hidden_size / moe_intermediate_size stay multiples of 16 so torch._grouped_mm's
    # alignment requirement on the contracting dims is met.
    return Qwen3VLMoeTextConfig(
        hidden_size=128,
        moe_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        hidden_act="silu",
    )


def _init_moe_block(config: Qwen3VLMoeTextConfig) -> Qwen3VLMoeTextSparseMoeBlock:
    """Build a MoE block with initialized experts.

    HF allocates the fused expert parameters with ``torch.empty`` and relies on
    ``PreTrainedModel._init_weights``, which a standalone block never runs — so they must be
    filled here or the forward would read uninitialized memory.
    """
    block = Qwen3VLMoeTextSparseMoeBlock(config)
    with torch.no_grad():
        nn.init.normal_(block.experts.gate_up_proj, mean=0.0, std=0.02)
        nn.init.normal_(block.experts.down_proj, mean=0.0, std=0.02)
    return block


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen3_vl_moe_grouped_mm_patch_stores_experts_output_first() -> None:
    """The patch keeps every state-dict key (the safetensors loader and the FSDP shard plan are
    keyed on them) and stores the two expert weights output-dimension first, values unchanged."""
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    config = _tiny_qwen3_vl_moe_text_config()
    block = _init_moe_block(config)
    before = {name: tensor.clone() for name, tensor in block.state_dict().items()}

    assert patch_qwen3_vl_moe_grouped_mm_experts(block) == 1

    after = block.state_dict()
    assert after.keys() == before.keys()
    for name, tensor in after.items():
        expected = before[name].mT if name.split(".")[-1] in ("gate_up_proj", "down_proj") else before[name]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert block.experts.gate_up_proj.is_contiguous() and block.experts.down_proj.is_contiguous()
    # The grouped_mm forward reads top_k off the experts; HF keeps it on the block.
    assert block.experts.top_k == config.num_experts_per_tok


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen3_vl_moe_grouped_mm_patch_lets_the_model_select_its_grouped_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patched HF experts keep their class, so configure_moe_grouped_gemm must still find them."""
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import interface
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig

    monkeypatch.setattr(interface, "_quack_unavailable", lambda: None)  # CPU test: quack can run
    block = _init_moe_block(_tiny_qwen3_vl_moe_text_config())
    assert interface.configure_moe_grouped_gemm(block, "torch") == 0  # unpatched HF experts run their own loop
    patch_qwen3_vl_moe_grouped_mm_experts(block)
    assert block.experts.backend_config == MoEBackendConfig()
    assert interface.configure_moe_grouped_gemm(block, "quack_dynamic") == 1
    assert block.experts.backend_config.grouped_gemm == "quack_dynamic"


@pytest.mark.L0
@pytest.mark.CPU
def test_configure_moe_grouped_gemm_leaves_unmarked_modules_with_a_backend_config_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only routed-experts modules are switched, not any module that stores its own ``backend_config``."""
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import MoEExperts, interface
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig

    monkeypatch.setattr(interface, "_quack_unavailable", lambda: None)  # CPU test: quack can run
    unrelated = nn.Linear(2, 2)
    unrelated.backend_config = MoEBackendConfig()
    experts = MoEExperts(hidden_size=8, intermediate_size=4, num_experts=4, top_k=2)
    assert interface.configure_moe_grouped_gemm(nn.Sequential(unrelated, experts), "quack_dynamic") == 1
    assert experts.backend_config.grouped_gemm == "quack_dynamic"
    assert unrelated.backend_config == MoEBackendConfig()


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen3_vl_moe_grouped_mm_patch_rejects_model_without_moe_blocks() -> None:
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    with pytest.raises(ValueError, match="Qwen3VLMoeTextSparseMoeBlock"):
        patch_qwen3_vl_moe_grouped_mm_experts(nn.Linear(2, 2))


class _RecordingExperts(nn.Module):
    """Stands in for the grouped_mm experts, whose kernels need CUDA and Triton.

    Lets the CPU job check what the patched block dispatches — the padding contract is
    routing bookkeeping, not arithmetic, so it does not need the real GEMMs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def forward(
        self,
        hidden_states: torch.Tensor,  # [num_tokens,hidden_size]
        topk_scores: torch.Tensor,  # [num_tokens,top_k]
        expert_indices: torch.Tensor,  # [num_tokens,top_k]
        num_tokens_per_expert: torch.Tensor,  # [num_experts]
        token_mask: torch.Tensor | None,  # [num_tokens]
    ) -> torch.Tensor:  # [num_tokens,hidden_size]
        self.calls.append((num_tokens_per_expert.clone(), None if token_mask is None else token_mask.clone()))
        return torch.zeros_like(hidden_states)


def _patched_block_with_recording_experts(
    config: Qwen3VLMoeTextConfig,
) -> tuple[Qwen3VLMoeTextSparseMoeBlock, _RecordingExperts]:
    """Patch a block, then swap its experts for the recorder — in that order, since the patch
    binds the grouped_mm forward onto whichever experts module the block owns at the time."""
    block = _init_moe_block(config)
    patch_qwen3_vl_moe_grouped_mm_experts(block)
    recorder = _RecordingExperts()
    block.experts = recorder
    return block, recorder


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_moe_block_dispatches_the_published_token_mask() -> None:
    """HF's block signature is ``forward(hidden_states)``, so the mask arrives out of band and
    has to reach the experts: it is what sends the padded rows to the sentinel group they skip,
    and the counts it produces are the group sizes the expert GEMM is sliced by."""
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    from cosmos_framework.model.common.moe import set_hf_moe_token_mask

    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    block, recorder = _patched_block_with_recording_experts(config)

    num_real, num_padding = 6, 2
    hidden_states = torch.randn(1, num_real + num_padding, config.hidden_size)  # [B,N_token,C]
    attention_mask = torch.tensor([[1] * num_real + [0] * num_padding], dtype=torch.long)  # [B,N_token]
    set_hf_moe_token_mask(block, attention_mask)

    block(hidden_states)

    num_tokens_per_expert, forwarded_mask = recorder.calls[-1]
    assert forwarded_mask is not None, "the experts must be told which rows are padding"
    assert forwarded_mask.tolist() == [True] * num_real + [False] * num_padding
    assert int(num_tokens_per_expert.sum()) == num_real * config.num_experts_per_tok


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_moe_block_rejects_a_token_mask_from_another_step() -> None:
    """Each step is padded to its own length, so a mask left over from the previous one would
    line up with the wrong rows. Fail rather than mask silently misaligned tokens."""
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    from cosmos_framework.model.common.moe import set_hf_moe_token_mask

    config = _tiny_qwen3_vl_moe_text_config()
    block, _ = _patched_block_with_recording_experts(config)
    set_hf_moe_token_mask(block, torch.ones(1, 16, dtype=torch.long))  # [B,N_token]

    with pytest.raises(ValueError, match="set_hf_moe_token_mask"):
        block(torch.randn(1, 32, config.hidden_size))  # [B,N_token,C]


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_moe_load_balancing_statistics_are_invariant_to_right_padding() -> None:
    """The auxiliary loss must describe the real tokens only.

    Padding rows still run the router — their rows exist in every tensor — so without the mask
    they land in the expert counts and in the mean router probability, and the aux loss trains
    the router to spread rows that carry no supervision (``ignore_index`` removes them from the
    cross-entropy, not from this). Growing a batch with padding must therefore leave every
    statistic, and the loss built from them, where they were.
    """
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss  # noqa: I001 - source import order
    from cosmos_framework.model.common.moe import set_hf_moe_token_mask

    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    block, _ = _patched_block_with_recording_experts(config)

    num_real, num_padding = 12, 20
    real = torch.randn(1, num_real, config.hidden_size)  # [B,N_content,C]
    # Padded with noise rather than zeros: the statistics must not depend on the padding's
    # content, and zeros would route every pad row to the same expert and hide a leak.
    padded = torch.cat([real, torch.randn(1, num_padding, config.hidden_size)], dim=1)  # [B,N_padded,C]
    attention_mask = torch.tensor([[1] * num_real + [0] * num_padding], dtype=torch.long)  # [B,N_padded]

    set_hf_moe_token_mask(block, None)
    _, real_metadata = block(real)  # [B,N_content,C], statistics

    set_hf_moe_token_mask(block, attention_mask)
    _, padded_metadata = block(padded)  # [B,N_padded,C], statistics

    assert real_metadata is not None and padded_metadata is not None
    assert padded_metadata.num_tokens.tolist() == [num_real]
    torch.testing.assert_close(padded_metadata.num_tokens, real_metadata.num_tokens)
    torch.testing.assert_close(padded_metadata.num_tokens_per_expert, real_metadata.num_tokens_per_expert)
    torch.testing.assert_close(padded_metadata.mean_router_prob_per_expert, real_metadata.mean_router_prob_per_expert)

    real_loss = compute_load_balancing_loss(real_metadata, coeff=0.01, method="local", device_mesh=None)
    padded_loss = compute_load_balancing_loss(padded_metadata, coeff=0.01, method="local", device_mesh=None)
    assert real_loss is not None and padded_loss is not None
    torch.testing.assert_close(padded_loss, real_loss)


def _block_diagonal_attention(
    query: torch.Tensor,  # [B,num_heads,N,head_dim]
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    scale: float | None,
) -> torch.Tensor:
    """Attention over each packed sequence separately, or over everything when not varlen.

    Gives the patched (packed) and unpatched (per-image) paths a common reference, so their
    outputs can be compared for equality rather than merely for shape.
    """
    if cu_seqlens is None:
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, scale=scale)
    bounds = cu_seqlens.tolist()
    return torch.cat(
        [
            torch.nn.functional.scaled_dot_product_attention(
                query[:, :, start:end], key[:, :, start:end], value[:, :, start:end], scale=scale
            )
            for start, end in zip(bounds, bounds[1:])
        ],
        dim=2,
    )


class _RecordingCosmosAttention:
    """Stands in for ``hf_attention_cosmos``, whose real backends need a GPU.

    Both paths speak this protocol — the unpatched tower resolves it out of HF's registry per
    image, the patched forward calls it once per block — so the two are told apart by which
    recorder instance is installed where, not by the signature.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(
        self,
        module: nn.Module,
        query: torch.Tensor,  # [B,num_heads,N,head_dim] (BHSD, HF's protocol)
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        scaling: float | None = None,
        dropout: float = 0.0,
        cu_seq_lens_q: torch.Tensor | None = None,
        cu_seq_lens_k: torch.Tensor | None = None,
        max_length_q: int | None = None,
        max_length_k: int | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, None]:
        self.calls.append(
            {
                "num_queries": query.shape[2],
                "is_causal": kwargs.get("is_causal"),
                "cu_seq_lens_q": cu_seq_lens_q,
                "cu_seq_lens_k": cu_seq_lens_k,
                "max_length_q": max_length_q,
                "max_length_k": max_length_k,
            }
        )
        out = _block_diagonal_attention(query, key, value, cu_seq_lens_q, scaling)
        return out.transpose(1, 2), None  # BSHD, as HF's attention protocol returns


@pytest.fixture(autouse=True)
def registered_cosmos_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the ``cosmos`` name resolvable in HF's registry for every test in this module.

    ``PreTrainedModel.__init__`` validates ``_attn_implementation`` against
    ``ALL_ATTENTION_FUNCTIONS`` and raises on an unknown name, so a tower configured for
    ``cosmos`` cannot even be constructed unless the name is registered. Production registers
    it in ``hf_model``, which these tests never go through — relying on that would make them
    pass or fail on whether some earlier test in the same worker happened to trigger the
    registration, since ``AttentionInterface.register`` writes a process-wide mapping.

    The entry raises rather than computing anything: tests that exercise HF's dispatch install
    their own recorder over it, and everywhere else a call arriving here means the patch failed
    to bypass the registry.
    """

    def unexpected_dispatch(*args: object, **kwargs: object) -> tuple[torch.Tensor, None]:
        raise AssertionError("attention was dispatched through ALL_ATTENTION_FUNCTIONS['cosmos']")

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "cosmos", unexpected_dispatch)


@pytest.fixture
def dispatched_cosmos_attention(
    monkeypatch: pytest.MonkeyPatch,
    registered_cosmos_attention: None,
) -> _RecordingCosmosAttention:
    """Register the recorder as the ``cosmos`` implementation, which is how an UNPATCHED tower
    reaches it. In place before any model is built, since HF resolves the name at forward.

    Depends on ``registered_cosmos_attention`` — unused here beyond ordering — so this
    recorder is guaranteed to land on top of that placeholder rather than under it.
    """
    recorder = _RecordingCosmosAttention()
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "cosmos", recorder)
    return recorder


@pytest.fixture
def direct_cosmos_attention(monkeypatch: pytest.MonkeyPatch) -> _RecordingCosmosAttention:
    """Swap the adapter symbol the PATCHED forward calls, bypassing HF's registry as it does.

    Must be in place before ``patch_qwen3_vl_vision_varlen_attention`` runs, since that is when
    the patch imports the name.
    """
    recorder = _RecordingCosmosAttention()
    monkeypatch.setattr(hf_attention_cosmos_module, "hf_attention_cosmos", recorder)
    return recorder


def _tiny_vision_model(depth: int = 2) -> Qwen3VLVisionModel:
    """Vision tower running the ``cosmos`` implementation, which is what the patch targets."""
    vision_config = _tiny_qwen3_vl_config(vision_depth=depth).vision_config
    # Set on the config the blocks are built from, so every attention module resolves "cosmos".
    vision_config._attn_implementation = "cosmos"
    model = Qwen3VLVisionModel(vision_config)
    model.eval()
    return model


def _vision_inputs(model: Qwen3VLVisionModel) -> tuple[torch.Tensor, torch.Tensor]:
    """Two images of different sizes, so packed and per-image attention actually differ."""
    grid_thw = torch.tensor([[1, 2, 2], [1, 4, 4]], dtype=torch.long)  # [N_image,3]
    config = model.config
    feature_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
    hidden_states = torch.randn(int(grid_thw.prod(-1).sum()), feature_dim)  # [N_patch,D]
    return hidden_states, grid_thw


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen3_vl_vision_varlen_patch_packs_the_images_into_one_call_per_block(
    dispatched_cosmos_attention: _RecordingCosmosAttention,
    direct_cosmos_attention: _RecordingCosmosAttention,
) -> None:
    """One attention call per block instead of one per image, with identical outputs.

    The per-image path is what costs a device-to-host sync per block (it splits on
    ``lengths.tolist()``); packing removes the sync, and must not move the numbers. The two
    runs land on different recorders because the patch calls the adapter directly while the
    unpatched tower resolves it through HF's registry.
    """
    torch.manual_seed(7)
    reference = _tiny_vision_model()
    patched = _tiny_vision_model()
    patched.load_state_dict(reference.state_dict())
    hidden_states, grid_thw = _vision_inputs(reference)
    depth = reference.config.depth

    with torch.no_grad():
        expected, expected_deepstack = reference(hidden_states, grid_thw)

    assert patch_qwen3_vl_vision_varlen_attention(patched) == depth
    with torch.no_grad():
        actual, actual_deepstack = patched(hidden_states, grid_thw)

    assert len(dispatched_cosmos_attention.calls) == depth * len(grid_thw), "unpatched: one call per image per block"
    assert len(direct_cosmos_attention.calls) == depth, "patched: one packed call per block"
    torch.testing.assert_close(actual, expected)
    for actual_features, expected_features in zip(actual_deepstack, expected_deepstack, strict=True):
        torch.testing.assert_close(actual_features, expected_features)


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen3_vl_vision_varlen_patch_passes_one_host_side_max_seqlen_to_every_block(
    direct_cosmos_attention: _RecordingCosmosAttention,
) -> None:
    """max_seqlen is the largest h*w, computed once by the tower and shared by its blocks.

    It has to be a Python int: reading it out of a tensor inside the block is the sync the
    patch exists to remove, and the varlen kernels need a host value regardless.
    """
    torch.manual_seed(11)
    model = _tiny_vision_model()
    hidden_states, grid_thw = _vision_inputs(model)
    largest_image = int((grid_thw[:, 1] * grid_thw[:, 2]).max())

    patch_qwen3_vl_vision_varlen_attention(model)
    with torch.no_grad():
        model(hidden_states, grid_thw)

    assert direct_cosmos_attention.calls
    for call in direct_cosmos_attention.calls:
        assert type(call["max_length_q"]) is int
        assert call["max_length_q"] == call["max_length_k"] == largest_image
        assert call["num_queries"] == int(grid_thw.prod(-1).sum()), "all patches in a single call"
        assert call["is_causal"] is False, "the vision tower is bidirectional"
        expected_cu_seqlens = torch.tensor([0, 4, 20], dtype=torch.int32)
        assert torch.equal(call["cu_seq_lens_q"], expected_cu_seqlens)
        assert torch.equal(call["cu_seq_lens_k"], expected_cu_seqlens)


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen3_vl_vision_varlen_patch_rejects_model_without_vision_tower() -> None:
    with pytest.raises(ValueError, match="Qwen3VLVisionModel"):
        patch_qwen3_vl_vision_varlen_attention(nn.Linear(2, 2))


@pytest.mark.L0
@pytest.mark.CPU
def test_patched_vision_attention_rejects_a_call_without_max_seqlen(
    direct_cosmos_attention: _RecordingCosmosAttention,
) -> None:
    """A block invoked outside its patched tower has no max_seqlen and must say so, rather
    than fall back to a silent per-call sync."""
    model = _tiny_vision_model()
    patch_qwen3_vl_vision_varlen_attention(model)

    with pytest.raises(ValueError, match="needs max_seqlen"):
        model.blocks[0].attn(
            torch.zeros(4, model.config.hidden_size),  # [N_patch,hidden_size]
            cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_collect_hf_moe_lbl_metadata_stacks_per_layer_stats_and_pops_them() -> None:
    """The collector must stack per-layer stats on a leading layer dim and clear the stash:
    the stashed router probabilities keep the step's autograd graph alive."""
    pytest.importorskip("triton", reason="grouped_mm experts import Triton kernels")
    # isort: off
    from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import LBLMetadata
    from cosmos_framework.model.common.moe import collect_hf_moe_lbl_metadata
    # isort: on

    config = _tiny_qwen3_vl_moe_text_config()
    net = nn.ModuleList([_init_moe_block(config) for _ in range(2)])
    assert collect_hf_moe_lbl_metadata(net) is None, "no forward has run yet"

    for layer_index, block in enumerate(net):
        block.lbl_metadata = LBLMetadata(
            num_tokens_per_expert=torch.full((config.num_experts,), layer_index, dtype=torch.int64),  # [E]
            num_tokens=torch.tensor([16], dtype=torch.int64),  # [1]
            mean_router_prob_per_expert=torch.full((config.num_experts,), 1.0 / config.num_experts),  # [E]
            top_k=torch.tensor([config.num_experts_per_tok], dtype=torch.int64),  # [1]
        )

    metadata = collect_hf_moe_lbl_metadata(net)
    assert metadata is not None
    assert metadata.num_tokens_per_expert.shape == (2, config.num_experts)
    assert metadata.mean_router_prob_per_expert.shape == (2, config.num_experts)
    assert metadata.num_tokens.shape == (2, 1)
    assert metadata.top_k.shape == (2, 1)
    # Layer order must survive the walk, otherwise per-layer stats get attributed wrongly.
    assert metadata.num_tokens_per_expert[:, 0].tolist() == [0, 1]
    assert collect_hf_moe_lbl_metadata(net) is None, "stash must be cleared by the collector"


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm experts require CUDA")
def test_qwen3_vl_moe_grouped_mm_patch_returns_lbl_metadata_through_checkpoint() -> None:
    """The forward and backward recompute return statistics without publishing them.

    The collector pops the stash once per forward, before backward, so anything the
    recompute re-stashes is never cleared. The module would then hold a tensor belonging to
    the RECOMPUTED graph and pin that layer's recomputed activations until the step ends —
    across all layers the recomputations accumulate rather than being freed one at a time,
    which is what OOMs Qwen3-VL-235B-A22B in its first backward.
    """
    from torch.utils.checkpoint import checkpoint

    from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss

    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    block = _init_moe_block(config).to(device="cuda", dtype=torch.bfloat16).train()
    patch_qwen3_vl_moe_grouped_mm_experts(block)

    hidden_states = torch.randn(  # [B,N_token,C]
        2, 64, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    # use_reentrant=False matches the CheckpointImpl.NO_REENTRANT default that
    # parallelize_vlm.apply_ac relies on.
    routed_out, metadata = checkpoint(block, hidden_states, use_reentrant=False)  # [B,N_token,C], statistics

    assert metadata is not None, "the real forward must return statistics"
    assert block.lbl_metadata is None, "only the decoder adapter may publish statistics"
    load_balancing_loss = compute_load_balancing_loss(metadata, coeff=0.01, method="local", device_mesh=None)
    assert load_balancing_loss is not None
    # Backward through both terms: the aux loss uses an explicit output of the checkpointed
    # region, so it drives recomputation while preserving the router's gradient connection.
    (routed_out.float().square().mean() + load_balancing_loss).backward()

    assert block.lbl_metadata is None, "the backward recompute re-stashed metadata, pinning the recomputed activations"
    assert block.gate.weight.grad is not None, "aux loss must still train the router"
    assert hidden_states.grad is not None, "the recompute must still produce input gradients"


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled grouped_mm experts require CUDA")
@pytest.mark.L1
def test_qwen3_vl_moe_decoder_compiles_with_lbl_and_checkpointing() -> None:
    """Exercise the real parallelization passes and grouped GEMMs with active auxiliary loss."""
    from types import SimpleNamespace  # noqa: I001
    from unittest.mock import patch

    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextDecoderLayer

    from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss
    from cosmos_framework.configs.base.defaults.activation_checkpointing import (
        ActivationCheckpointingConfig,
    )
    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
    from cosmos_framework.runtime.manifests.reasoner import build_hf_model
    from cosmos_framework.model.reasoner.parallelize import parallelize
    from cosmos_framework.model.common.moe import collect_hf_moe_lbl_metadata, set_hf_moe_token_mask
    from cosmos_framework.parallelism.mesh import ParallelDims

    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    config.num_attention_heads = 4
    config.num_key_value_heads = 4
    config.head_dim = 32
    config._attn_implementation = "sdpa"
    decoder = Qwen3VLMoeTextDecoderLayer(config, layer_idx=0)
    decoder.mlp = _init_moe_block(config)
    root = nn.Module()
    root._no_split_modules = ["Qwen3VLMoeTextDecoderLayer"]
    root.layers = nn.ModuleList([decoder])
    root = root.to(device="cuda", dtype=torch.bfloat16).train()
    hf_config = SimpleNamespace(model_type="qwen3_vl_moe", vision_config=SimpleNamespace())
    with (
        patch(
            "cosmos_framework.runtime.manifests.reasoner.AutoConfig.from_pretrained",
            return_value=hf_config,
        ),
        patch(
            "cosmos_framework.runtime.manifests.reasoner.AutoModelForImageTextToText.from_config",
            return_value=root,
        ),
    ):
        model = build_hf_model("cuda-test-model", dtype=torch.bfloat16, attn_implementation="sdpa")
    # Grouped kernels and compile are real; distributed sharding is a separate integration test.
    with patch("cosmos_framework.model.reasoner.parallelize.apply_fsdp"):
        parallelize(
            model,
            ParallelDims(world_size=1, dp_shard=1, dp_replicate=1),
            ParallelismConfig(),
            "bfloat16",
            ActivationCheckpointingConfig(mode="full"),
            CompileConfig(enabled=True, compile_dynamic=True),
        )

    for tokens in (32, 48):
        root.zero_grad(set_to_none=True)
        real_tokens = tokens if tokens == 32 else tokens - 8
        attention_mask = (
            None if tokens == real_tokens else (torch.arange(tokens, device="cuda") < real_tokens).unsqueeze(0)
        )  # [B,T] or None
        set_hf_moe_token_mask(root, attention_mask)
        inputs = torch.randn(
            1, tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )  # [B,T,D]
        positions = (
            torch.ones(1, tokens, config.head_dim, device="cuda", dtype=torch.bfloat16),  # [B,T,head_dim]
            torch.zeros(1, tokens, config.head_dim, device="cuda", dtype=torch.bfloat16),  # [B,T,head_dim]
        )
        output = root.layers[0](inputs, position_embeddings=positions)  # [B,T,D]
        metadata = collect_hf_moe_lbl_metadata(root)
        assert metadata is not None
        assert metadata.num_tokens.item() == real_tokens
        assert metadata.num_tokens_per_expert.sum().item() == real_tokens * config.num_experts_per_tok
        auxiliary = compute_load_balancing_loss(metadata, coeff=0.008, method="local", device_mesh=None)  # []
        assert auxiliary is not None and torch.isfinite(auxiliary)
        auxiliary.backward()
        assert decoder.mlp.lbl_metadata is None, "checkpoint recomputation must not publish again"
        assert decoder.mlp.gate.weight.grad is not None
        assert decoder.mlp.gate.weight.grad.float().norm() > 0
        expert_gradient = decoder.mlp.experts.gate_up_proj.grad  # [E,2I,D] or None
        assert expert_gradient is None or torch.count_nonzero(expert_gradient) == 0, "LBL must not train expert weights"
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
        assert output.shape == inputs.shape


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm experts require CUDA")
def test_qwen3_vl_moe_grouped_mm_patch_returns_lbl_metadata() -> None:
    """End-to-end: the patched forward returns routing stats that are turned into a
    load-balancing loss whose gradient reaches the router — and only the router."""
    from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss

    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    block = _init_moe_block(config).to(device="cuda", dtype=torch.bfloat16).train()
    patch_qwen3_vl_moe_grouped_mm_experts(block)

    num_tokens = 2 * 64
    hidden_states = torch.randn(2, 64, config.hidden_size, device="cuda", dtype=torch.bfloat16)  # [B,N_token,C]
    _, metadata = block(hidden_states)  # [B,N_token,C], statistics
    assert metadata is not None
    assert block.lbl_metadata is None, "the MoE forward must not publish statistics"
    assert metadata.num_tokens.tolist() == [num_tokens]
    assert metadata.top_k.tolist() == [config.num_experts_per_tok]
    # Every token is routed to exactly top_k experts, and the router probabilities are a
    # softmax over experts averaged across tokens.
    assert metadata.num_tokens_per_expert.sum().item() == num_tokens * config.num_experts_per_tok
    torch.testing.assert_close(
        metadata.mean_router_prob_per_expert.sum(), torch.ones((), device="cuda"), atol=1e-3, rtol=1e-3
    )

    load_balancing_loss = compute_load_balancing_loss(metadata, coeff=0.01, method="local", device_mesh=None)
    assert load_balancing_loss is not None
    assert torch.isfinite(load_balancing_loss)
    load_balancing_loss.backward()
    assert block.gate.weight.grad is not None, "aux loss must train the router"
    assert block.experts.gate_up_proj.grad is None, "token counts must stay non-differentiable"


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm experts require CUDA")
def test_qwen3_vl_moe_grouped_mm_patch_leaves_padding_out_of_the_expert_gemm() -> None:
    """The same padding contract as the CPU statistics test, through the real kernels: the
    padded rows are routed to a group the permutation never reaches, so they cost no expert
    compute, come back as zeros, and leave the real rows exactly where they were."""
    from cosmos_framework.model.common.moe import set_hf_moe_token_mask

    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    block = _init_moe_block(config).to(device="cuda", dtype=torch.bfloat16).train()
    patch_qwen3_vl_moe_grouped_mm_experts(block)

    num_real, num_padding = 48, 16
    real = torch.randn(1, num_real, config.hidden_size, device="cuda", dtype=torch.bfloat16)  # [B,N_content,C]
    padding = torch.randn(1, num_padding, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    padded = torch.cat([real, padding], dim=1)  # [B,N_padded,C]
    attention_mask = torch.tensor([[1] * num_real + [0] * num_padding], device="cuda")  # [B,N_padded]

    with torch.no_grad():
        set_hf_moe_token_mask(block, None)
        real_out, _ = block(real)  # [B,N_content,C], None
        set_hf_moe_token_mask(block, attention_mask)
        padded_out, _ = block(padded)  # [B,N_padded,C], None

    torch.testing.assert_close(padded_out[:, :num_real], real_out)
    assert bool((padded_out[:, num_real:] == 0).all()), "padding rows must never reach an expert"


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm experts require CUDA")
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_qwen3_vl_moe_grouped_mm_patch_matches_hf_experts(training: bool) -> None:
    torch.manual_seed(0)
    config = _tiny_qwen3_vl_moe_text_config()
    reference = _init_moe_block(config)
    patched = _init_moe_block(config)
    patched.load_state_dict(reference.state_dict())
    reference = reference.to(device="cuda", dtype=torch.bfloat16).train(training)
    patched = patched.to(device="cuda", dtype=torch.bfloat16).train(training)
    patch_qwen3_vl_moe_grouped_mm_experts(patched)

    hidden_states = torch.randn(2, 64, config.hidden_size, device="cuda", dtype=torch.bfloat16)  # [B,N_token,C]
    with torch.no_grad():
        reference_out, _ = reference(hidden_states)  # [B,N_token,C], [B*N_token,E]
        patched_out, metadata = patched(hidden_states)  # [B,N_token,C], statistics

    assert patched_out.shape == reference_out.shape
    # HF's router_logits slot contains reduced statistics: `output_router_logits=True` is
    # unsupported by the patch and must fail rather than bypass those statistics.
    assert metadata.num_tokens_per_expert.shape == (config.num_experts,)
    # The grouped_mm path applies the routing weight before down_proj (HF applies it after)
    # and accumulates over a different expert order, so bf16 rounding differs per element.
    # Compare in the relative-L2 sense instead of elementwise.
    relative_error = (patched_out.float() - reference_out.float()).norm() / reference_out.float().norm()
    assert relative_error < 2e-2, f"grouped_mm experts diverged from HF experts: {relative_error.item()}"
