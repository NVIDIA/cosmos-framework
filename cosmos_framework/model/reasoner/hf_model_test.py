# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


import functools
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig
from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.model.reasoner import hf_model as hf_model_module
from cosmos_framework.model.reasoner.hf_model import HFModel


def _make_audio_wrapper(*, freeze_projector: bool, freeze_encoder: bool = True) -> HFModel:
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    # State HFModel.__init__ sets; these helpers bypass it.
    wrapper._cosmos_validation_video_cache_keys = None
    wrapper._cosmos_validation_video_cache_active = False
    wrapper._cosmos_validation_video_feature_cache = None
    wrapper.sound_und = True
    wrapper.sound_und_config = SoundUnderstandingConfig(
        freeze_projector=freeze_projector, freeze_encoder=freeze_encoder
    )
    wrapper.model = nn.Module()
    wrapper.model.sound_und_model = nn.Module()
    wrapper.model.sound_und_model.encoder = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
    wrapper.model.sound_und_model.encoder.requires_grad_(not freeze_encoder)
    wrapper.model.sound_und_model.projector = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
    if freeze_projector:
        wrapper.model.sound_und_model.projector.requires_grad_(False)
    return wrapper


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("freeze_projector", [False, True])
@pytest.mark.parametrize("freeze_encoder", [False, True])
def test_train_keeps_only_immutable_audio_modules_in_eval(freeze_projector: bool, freeze_encoder: bool) -> None:
    wrapper = _make_audio_wrapper(freeze_projector=freeze_projector, freeze_encoder=freeze_encoder)

    wrapper.train(True)

    assert wrapper.model.sound_und_model.encoder.training is (not freeze_encoder)
    assert wrapper.model.sound_und_model.projector.training is (not freeze_projector)


# --- HFModel.forward kwarg filtering ----------------------------------------


class _FakeHFBackbone(nn.Module):
    """Stands in for an HF ``*ForConditionalGeneration``: a handful of named inputs plus the
    ``**kwargs`` that real HF code threads down into every decoder layer.

    That threading is the whole reason ``HFModel.forward`` allowlists: anything landing in
    ``extra`` here reaches the checkpointed blocks in a real model, where torch.compile
    turns it into a guard (a per-sample string like ``__url__`` then forces a recompile
    every step until Dynamo hits ``recompile_limit`` and drops to eager for good).
    """

    def __init__(self) -> None:
        super().__init__()
        self.named: dict[str, torch.Tensor | None] = {}
        self.extra: dict[str, object] = {}

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs: object,
    ) -> SimpleNamespace:
        self.named = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        self.extra = dict(kwargs)
        return SimpleNamespace(logits=torch.zeros(1, 1, 1))  # [B,T,V]


def _hf_model_with(backbone: nn.Module, *, model_type: str = "qwen3_vl_moe") -> HFModel:
    """Build an HFModel around ``backbone`` without running ``__init__`` (which would
    meta-init a real HF model). ``nn.Module.__init__`` is still required so that assigning
    a sub-module goes through ``nn.Module.__setattr__``."""
    model = HFModel.__new__(HFModel)
    nn.Module.__init__(model)
    # State HFModel.__init__ sets; these helpers bypass it.
    model._cosmos_validation_video_cache_keys = None
    model._cosmos_validation_video_cache_active = False
    model._cosmos_validation_video_feature_cache = None
    model.model = backbone
    model.hf_config = SimpleNamespace(model_type=model_type)
    return model


def _model_inputs() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),  # [B,T]
        "attention_mask": torch.ones(1, 4, dtype=torch.long),  # [B,T]
        "labels": torch.zeros(1, 4, dtype=torch.long),  # [B,T]
        "pixel_values": torch.zeros(8, 16),  # [N_patches,patch_dim]
        "image_grid_thw": torch.tensor([[1, 2, 4]]),  # [N_images,3]
    }


def _batch_strays() -> dict[str, object]:
    """The non-model keys a real training batch carries, per the iteration logs: WebDataset
    bookkeeping, collate telemetry, decode leftovers, and another architecture's arg."""
    return {
        "__url__": ["vlm-db-exports/spatial_g3d/mmsi_inhouse_v0_arkitscenes/00004110.tar"],
        "__key__": ["mmsi_inhouse_v0_arkitscenes__9d99bf68"],
        "dataset_name": ["mmsi_inhouse_v0_arkitscenes"],
        "dialog_str": ["<|im_start|>"],
        "sample_index": torch.tensor([3]),  # [B]
        "dataset_weight": torch.ones(1),  # [B]
        "token_mask": torch.ones(1, 4, dtype=torch.bool),  # [B,T]
        "pad_token_id": torch.tensor([0]),  # [B]
        "ignore_index": torch.tensor([IGNORE_INDEX]),  # [B]
        "collated": True,
        "content_tokens": 4,
        "supervised_tokens": 2,
        "seq_max_len": 4,
        "sum_len_sq": 16,
        "predicted_runtime_ms": 12.5,
        "singleton_cause": 0,
        "over_budget": 0,
        "raw_image": object(),
        # image_sizes is LLaVA-style; Qwen-VL carries the same information in image_grid_thw.
        "image_sizes": torch.tensor([[4, 4]]),  # [N_images,2]
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_forward_drops_batch_keys_the_model_does_not_declare():
    """Only signature-declared inputs reach the model; ``use_cache=False`` is the sole
    addition. Guards the recompile-storm regression: with a blocklist, ``__url__`` reached
    every block and its value guard failed on every iteration."""
    backbone = _FakeHFBackbone()
    model = _hf_model_with(backbone)

    model(**_model_inputs(), **_batch_strays())

    assert backbone.extra == {"use_cache": False}
    assert all(value is not None for value in backbone.named.values())


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_forward_keeps_kwargs_passthroughs_the_signature_omits():
    """second_per_grid_ts and output_router_logits are consumed out of ``**kwargs`` rather
    than declared, so the allowlist has to carry them explicitly."""
    backbone = _FakeHFBackbone()
    model = _hf_model_with(backbone)

    model(
        **_model_inputs(),
        **_batch_strays(),
        second_per_grid_ts=torch.tensor([1.0]),  # [N_videos]
        output_router_logits=True,
    )

    assert set(backbone.extra) == {"use_cache", "second_per_grid_ts", "output_router_logits"}


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_forward_keeps_inputs_a_patched_signature_advertises():
    """The audio pathway wraps ``model.forward`` and pops audio_features out of ``**kwargs``,
    which the allowlist would drop — except ``patch_reasoner_audio_forward`` publishes a
    ``__signature__`` naming those inputs keyword-only. This pins that contract: what the
    allowlist reads is the published signature, not the wrapped function's."""
    backbone = _FakeHFBackbone()
    unpatched_forward = backbone.forward

    @functools.wraps(unpatched_forward)
    def patched_forward(**kwargs: object) -> SimpleNamespace:
        kwargs.pop("audio_features", None)
        return unpatched_forward(**kwargs)

    # Keyword-only parameters have to precede **kwargs, so insert where the real patch does.
    published = inspect.signature(unpatched_forward)
    parameters: list[inspect.Parameter] = []
    for parameter in published.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            parameters.append(inspect.Parameter("audio_features", inspect.Parameter.KEYWORD_ONLY, default=None))
        parameters.append(parameter)
    patched_forward.__signature__ = published.replace(parameters=parameters)  # type: ignore[attr-defined]
    backbone.forward = patched_forward  # type: ignore[method-assign]
    model = _hf_model_with(backbone)

    model(**_model_inputs(), **_batch_strays(), audio_features=torch.zeros(1, 3, 128))  # [B,frames,mel]

    assert "audio_features" in model._forward_keys
    assert "__url__" not in model._forward_keys


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model_type", ["nemotron_vl", "nemotron_siglip2"])
def test_hf_forward_drops_attention_mask_for_nemotron_vl_aliases(model_type: str) -> None:
    """Both Nemotron VL model-type aliases must trigger the explicit attention-mask pop."""
    backbone = _FakeHFBackbone()
    model = _hf_model_with(backbone, model_type=model_type)

    model(**_model_inputs())

    assert backbone.named["attention_mask"] is None
    assert backbone.named["input_ids"] is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_forward_logs_dropped_keys_once_and_names_them(monkeypatch: pytest.MonkeyPatch):
    """The drop set has to be auditable at startup — that log line is the only warning if a
    real model input is ever dropped — but must not repeat every step."""
    messages: list[str] = []
    monkeypatch.setattr(hf_model_module.log, "info", lambda msg, *args, **kwargs: messages.append(msg))
    model = _hf_model_with(_FakeHFBackbone())

    model(**_model_inputs(), **_batch_strays())
    model(**_model_inputs(), **_batch_strays())

    assert len(messages) == 1
    assert "__url__" in messages[0]
    assert "predicted_runtime_ms" in messages[0]


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_forward_stays_silent_when_nothing_is_dropped(monkeypatch: pytest.MonkeyPatch):
    messages: list[str] = []
    monkeypatch.setattr(hf_model_module.log, "info", lambda msg, *args, **kwargs: messages.append(msg))
    model = _hf_model_with(_FakeHFBackbone())

    model(**_model_inputs())

    assert messages == []


@pytest.mark.L0
@pytest.mark.CPU
def test_validation_cache_bypasses_span_local_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Different slices of one video can have identical grids and cache keys."""

    class Visual(nn.Module):
        spatial_merge_size: int = 1

        def forward(self, pixels: torch.Tensor, grid: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
            return pixels, [pixels + 1]

    visual = Visual()
    backbone = _FakeHFBackbone()
    target = nn.Module()
    target.visual = visual
    backbone.model = target
    wrapper = _hf_model_with(backbone, model_type="qwen3_vl")
    monkeypatch.setenv("COSMOS_FRAMEWORK_VALIDATION_VIDEO_FEATURE_CACHE_SIZE", "2")
    wrapper._configure_validation_video_feature_cache()
    wrapper._cosmos_validation_video_cache_active = True
    wrapper._cosmos_validation_video_cache_keys = ["same-video"]
    grid = torch.tensor([[3, 1, 1]])
    frames = torch.arange(6).view(-1, 1)
    # The cache is installed before apply_cp attaches the group.
    monkeypatch.setattr(target, "_cosmos_cp_local_vision_group", object(), raising=False)
    for pixels in (frames[:3], frames[2:5]):
        main, layers = visual(pixels, grid)
        torch.testing.assert_close(main, pixels)
        torch.testing.assert_close(layers[0], pixels + 1)
    stats = wrapper.clear_validation_video_feature_cache()
    assert stats is not None and stats["entries"] == 0

    monkeypatch.delattr(target, "_cosmos_cp_local_vision_group")
    visual(frames[:3], grid)
    visual(frames[:3], grid)
    stats = wrapper.clear_validation_video_feature_cache()
    assert stats is not None and stats["hits"] == 1
