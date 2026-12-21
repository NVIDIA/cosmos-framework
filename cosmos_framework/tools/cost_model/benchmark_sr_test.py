# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Paired super-resolution points of the cost-model benchmark.

The benchmark prices an SR sample by ``SampleSpec.vision_tokens`` (HR target plus cropped
LR condition) and feeds the model a synthetic ``[LR, HR]`` batch. Both are checked here
against the training executor's own paired-SR validator, which rejects a malformed sample
and states the packed-token lower bound it computes for a well-formed one.
"""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.configs.base.defaults.high_resolution import (
    HighResolutionConfig,
    ResolutionCapability,
)
from cosmos_framework.data.generator.cost_model.estimator import (
    FlopFlags,
    descriptor_from_hf_text_config,
    flops_per_sample,
)
from cosmos_framework.data.generator.cost_model.spec import SampleSpec
from cosmos_framework.runtime.manifests import wan2pt2 as wan2pt2_module
from cosmos_framework.runtime.profiling.flops import compute_wan_vae_encoder_flops
from cosmos_framework.tools.cost_model import benchmark
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import (
    MoTPipeline,
    flatten_multi_vision_items_inplace,
)

# The routes the v2p1 midtraining experiment declares.
ROUTES = [("1080", "544"), ("1440", "720")]
# Text, begin-of-generation and end-of-sequence markers the validator adds to each sample's lower bound.
SPECIAL_TOKENS = 2
# A small architecture: only the difference the LR encode makes is checked.
TINY_TEXT_CONFIG = {
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "intermediate_size": 256,
    "vocab_size": 1000,
}


class _FakeWanTokenizer:
    is_causal: bool = True
    latent_ch: int = 48
    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    encode_chunk_frames: dict[str, int] = {"544": 8, "720": 8, "1080": 8, "1440": 8}

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // self.temporal_compression_factor

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        return (num_latent_frames - 1) * self.temporal_compression_factor + 1


def _training_model(spec: SampleSpec, max_num_tokens_after_packing: int) -> SimpleNamespace:
    """An executor double declaring exactly the capability ``spec`` needs, as the experiment does."""
    assert spec.lr_resolution is not None
    capability = ResolutionCapability(
        modality="image2image" if spec.modality == "image" else "video2video",
        hr_resolution=spec.resolution,
        num_frames=spec.num_pixel_frames,
        tokenizer_resolution=spec.resolution,
        lr_resolution=spec.lr_resolution,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            high_resolution=HighResolutionConfig(
                enabled=True, sr_workflow="sequence_lr_conditioning", capabilities=[capability]
            ),
            diffusion_expert_config=SimpleNamespace(patch_spatial=spec.patch_spatial),
            rectified_flow_training_config=SimpleNamespace(shift=5, shift_image=None),
            max_num_tokens_after_packing=max_num_tokens_after_packing,
            parallelism=SimpleNamespace(vae_load_balance_group_size=1),
            video_temporal_causal=False,
        ),
        tokenizer_vision_gen=_FakeWanTokenizer(),
        input_image_key="images",
        input_video_key="video",
        llm_special_tokens={"eos_token_id": 0, "start_of_generation": 1},
        _derive_include_end_of_generation_token=lambda: False,
        _unwrap_vision_item=MoTPipeline._unwrap_vision_item,
        is_image_batch=lambda data_batch: "images" in data_batch,
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
    )
    # The executor reads its pipeline's components and config; one double serves both roles.
    model.pipeline = model
    return model


def _synthetic_batch(spec: SampleSpec, batch_size: int) -> dict:
    height, width = spec.pixel_shape
    return benchmark.synthetic_batch(
        spec.modality,
        height,
        width,
        spec.num_pixel_frames,
        batch_size,
        spec.text_tokens,
        lr_shape=spec.lr_pixel_shape,
        lr_resolution=spec.lr_resolution,
    )


@pytest.fixture
def on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the synthetic batch's ``.cuda()`` tensors on the CPU, and the VAE a test double."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("hr", "lr"), ROUTES)
@pytest.mark.parametrize("frames", [1, 17])
def test_synthetic_sr_batch_passes_the_validator_at_the_spec_token_count(
    on_cpu: None, hr: str, lr: str, frames: int
) -> None:
    """The validator's packed-token lower bound for the synthetic batch is exactly what the spec prices."""
    spec = SampleSpec(
        modality="image" if frames == 1 else "video",
        resolution=hr,
        num_pixel_frames=frames,
        text_tokens=64,
        lr_resolution=lr,
    )
    batch_size = 2
    expected = batch_size * (spec.vision_tokens + SPECIAL_TOKENS)

    batch = _synthetic_batch(spec, batch_size)
    MoTPipelineExecutor._prepare_high_resolution_training_batch(
        _training_model(spec, expected), batch, batch["sequence_plan"]
    )
    assert batch["vision_tokenizer_resolution"] == [lr, hr] * batch_size

    batch = _synthetic_batch(spec, batch_size)
    with pytest.raises(ValueError, match=f"requires at least {expected} packed tokens"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            _training_model(spec, expected - 1), batch, batch["sequence_plan"]
        )


def _training_step_layout(model: SimpleNamespace, batch: dict) -> None:
    """The in-place rewrites a training step makes to its batch: SR preparation, then the multi-item flatten."""
    MoTPipelineExecutor._prepare_high_resolution_training_batch(model, batch, batch["sequence_plan"])
    flatten_multi_vision_items_inplace(model, batch)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("frames", [1, 17])
def test_every_step_gets_an_unprepared_sr_batch(on_cpu: None, frames: int) -> None:
    """The benchmark reuses one batch for all its steps; a paired-SR one must survive being trained on."""
    spec = SampleSpec(
        modality="image" if frames == 1 else "video",
        resolution="1080",
        num_pixel_frames=frames,
        text_tokens=64,
        lr_resolution="544",
    )
    model = _training_model(spec, 10_000_000)
    batch = _synthetic_batch(spec, batch_size=2)
    media_key = "images" if frames == 1 else "video"
    lr, hr = batch[media_key][0]

    for _ in range(3):
        _training_step_layout(model, benchmark.step_batch(batch))

    # The original still holds per-sample [LR, HR] lists over the very same tensors.
    assert [len(items) for items in batch[media_key]] == [2, 2]
    assert batch[media_key][0][0] is lr and batch[media_key][0][1] is hr
    assert "vision_tokenizer_resolution" not in batch and "num_vision_items_per_sample" not in batch
    # Without the copy, the second step would be handed the batch the first one rewrote.
    _training_step_layout(model, batch)
    with pytest.raises(ValueError, match="one vision list per sample"):
        _training_step_layout(model, batch)


@pytest.mark.L0
@pytest.mark.CPU
def test_an_ordinary_batch_is_not_copied() -> None:
    batch = {"video": [[torch.zeros(1)]], "sequence_plan": []}
    assert benchmark.step_batch(batch) is batch


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_spec_prices_the_lr_condition_as_generation_tokens() -> None:
    plain = SampleSpec(modality="video", resolution="1080", num_pixel_frames=397, text_tokens=2048)
    paired = SampleSpec(
        modality="video", resolution="1080", num_pixel_frames=397, text_tokens=2048, lr_resolution="544"
    )

    assert paired.hr_vision_tokens == plain.vision_tokens
    assert paired.lr_pixel_shape == (544, 960)
    assert paired.lr_vision_tokens == paired.latent_frames * 17 * 30
    assert paired.gen_tokens == plain.gen_tokens + paired.lr_vision_tokens
    assert paired.name == "sr_1080from544_397f"
    assert SampleSpec(modality="image", resolution="1440", lr_resolution="720").name == "sr_image_1440from720"

    # The LR's VAE encode is priced too, on top of the extra tokens.
    descriptor = descriptor_from_hf_text_config(TINY_TEXT_CONFIG)

    def vae_flops(spec: SampleSpec) -> float:
        with_vae = flops_per_sample(descriptor, spec, FlopFlags())
        return with_vae - flops_per_sample(descriptor, spec, FlopFlags(include_vae_encoder=False))

    lr_encode = compute_wan_vae_encoder_flops(B=1, T=397, H=544, W=960, z_dim=FlopFlags().vae_latent_channels)
    assert vae_flops(paired) == pytest.approx(vae_flops(plain) + float(lr_encode))


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_spec_rejects_an_lr_tier_that_is_not_smaller() -> None:
    with pytest.raises(ValueError, match="must be smaller than the HR tier"):
        SampleSpec(modality="video", resolution="720", num_pixel_frames=17, lr_resolution="1080")


@pytest.mark.L0
@pytest.mark.CPU
def test_sweep_specs_follow_the_routes_instead_of_the_resolutions() -> None:
    specs = benchmark.build_sweep_specs(["256"], [1, 17], "16,9", [2048], sr_routes=ROUTES)

    assert [spec.name for spec in specs] == [
        "sr_image_1080from544",
        "sr_1080from544_17f",
        "sr_image_1440from720",
        "sr_1440from720_17f",
    ]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("route", ["1080", "1080:", ":544", "1080:544:272"])
def test_malformed_sr_route_is_refused(route: str) -> None:
    with pytest.raises(ValueError, match="HR:LR resolution tiers"):
        benchmark.BenchmarkConfig(output_dir="unused", sr_routes=[route])
