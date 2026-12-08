# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for DeTok-style UniAE latent-denoising training."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    DiagonalGaussianDistribution,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.config import (
    LatentDenoisingTrainingConfig,
    LatentDenoisingValidationConfig,
    ModelConfig,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

pytestmark = [pytest.mark.L0]


def _make_denoising_model(*, corruption_level: float) -> TokenizerPipeline:
    model = TokenizerPipeline.__new__(TokenizerPipeline)
    nn.Module.__init__(model)
    model.config = ModelConfig(
        eval_fid=False,
        latent_denoising=LatentDenoisingTrainingConfig(
            enabled=True,
            corruption_level_min=corruption_level,
            corruption_level_max=corruption_level,
            clean_sample_probability=0.0,
            noise_std=1.0,
            latent_norm_path="unused-in-this-unit-test",
        ),
    )
    model.network = SimpleNamespace(latent_channels=2, use_quantizer=False)
    model.register_buffer("_latent_denoising_mean", torch.tensor([1.0, -2.0]), persistent=False)  # [2]
    model.register_buffer("_latent_denoising_std", torch.tensor([0.5, 4.0]), persistent=False)  # [2]
    return model


def _make_corruption_generator(seed: int = 1234) -> torch.Generator:
    """Return a local CPU generator for direct corruption-helper tests."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _make_denoising_identity_batch(*, sample_index: int = 3, accumulation_slot: int = 0) -> dict[str, object]:
    """Return one complete no-replacement identity accepted by stateless denoising."""
    return {
        "task_type": "image_rec_p1",
        "_tokenizer_latent_denoising_accumulation_slot": accumulation_slot,
        "sample_rank": torch.tensor([0]),  # [N]
        "sample_worker_id": torch.tensor([1]),  # [N]
        "sample_epoch": torch.tensor([2]),  # [N]
        "sample_index": torch.tensor([sample_index]),  # [N]
        "sample_resume_anchor_epoch": torch.tensor([2]),  # [N]
        "sample_resume_anchor_index": torch.tensor([3]),  # [N]
        "sample_resume_anchor_sample_offset": torch.tensor([0]),  # [N]
        "sample_stream_name": ["image_rec_p1"],
        "sample_topology_fingerprint": ["topology-digest"],
    }


def test_reconstruction_latent_mode_rejects_unknown_value_before_network_construction() -> None:
    with pytest.raises(ValueError, match="reconstruction_latent_mode must be one of"):
        TokenizerPipeline(ModelConfig(network=None, eval_fid=False, reconstruction_latent_mode="median"))


@pytest.mark.parametrize("mode", ["sample", "mean"])
def test_reconstruction_latent_mode_controls_projection_gradient_routing(mode: str) -> None:
    model = TokenizerPipeline.__new__(TokenizerPipeline)
    executor = TokenizerExecutor(model)
    nn.Module.__init__(model)
    model.config = ModelConfig(eval_fid=False, reconstruction_latent_mode=mode)
    posterior_parameters = torch.tensor(  # [2,4]
        [
            [1.0, -2.0, -0.4, 0.2],
            [0.5, 3.0, 0.6, -0.8],
        ],
        requires_grad=True,
    )
    posterior = DiagonalGaussianDistribution(posterior_parameters)
    decoder = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        decoder.weight.copy_(torch.tensor([[0.75, -1.25]]))  # [1,2]

    torch.manual_seed(1234)
    latent = executor._select_reconstruction_latent(posterior)  # [2,2]
    reconstruction = decoder(latent)  # [2,1]
    loss = reconstruction.sum()  # []
    loss.backward()

    assert posterior_parameters.grad is not None
    mean_gradient = posterior_parameters.grad[:, :2]  # [2,2]
    log_variance_gradient = posterior_parameters.grad[:, 2:]  # [2,2]
    assert decoder.weight.grad is not None
    assert torch.count_nonzero(decoder.weight.grad) > 0
    assert torch.count_nonzero(mean_gradient) == mean_gradient.numel()
    if mode == "sample":
        assert torch.count_nonzero(log_variance_gradient) == log_variance_gradient.numel()
    else:
        torch.testing.assert_close(log_variance_gradient, torch.zeros_like(log_variance_gradient))


def test_prepare_latent_denoising_uses_selected_clean_latent_and_preserves_encoder_gradient() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    clean_latent = torch.tensor(  # [4,2]
        [
            [1.0, -2.0],
            [1.5, 2.0],
            [0.5, -6.0],
            [2.0, 6.0],
        ],
        requires_grad=True,
    )
    coords = torch.tensor(  # [4,4]
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [1, 0, 0, 1],
        ],
        dtype=torch.int32,
    )
    latent_template = SparseTensor(feats=torch.zeros_like(clean_latent), coords=coords)  # [4,2]

    noisy_latent, stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=_make_corruption_generator(),
    )
    loss = noisy_latent.feats.sum()  # []
    loss.backward()

    torch.testing.assert_close(clean_latent.grad, torch.full_like(clean_latent, 0.8))
    torch.testing.assert_close(stats["level_mean"], torch.tensor(0.2))
    torch.testing.assert_close(stats["clean_fraction"], torch.tensor(0.0))


def test_prepare_latent_denoising_exact_clean_anchor_matches_selected_latent() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    model.config.latent_denoising.clean_sample_probability = 1.0
    clean_latent = torch.tensor([[1.5, 2.0], [0.5, -6.0]])  # [2,2]
    coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.int32)  # [2,4]
    latent_template = SparseTensor(feats=torch.zeros_like(clean_latent), coords=coords)  # [2,2]

    noisy_latent, stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=_make_corruption_generator(),
    )

    torch.testing.assert_close(noisy_latent.feats, clean_latent)
    torch.testing.assert_close(stats["clean_fraction"], torch.tensor(1.0))


def test_training_step_selects_once_and_passes_same_latent_to_denoising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
    import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as sparse_utils

    coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.int32)  # [2,4]
    input_sparse = SparseTensor(feats=torch.ones(2, 3), coords=coords)  # [2,3]
    posterior_parameters = SparseTensor(feats=torch.ones(2, 4), coords=coords)  # [2,4]
    selected_latent = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # [2,2]
    denoised_latent = selected_latent + 10.0  # [2,2]
    select_calls: list[object] = []
    denoising_inputs: list[torch.Tensor] = []
    decoder_inputs: list[torch.Tensor] = []

    model = TokenizerPipeline.__new__(TokenizerPipeline)
    executor = TokenizerExecutor(model)
    nn.Module.__init__(model)
    model.config = ModelConfig(
        eval_fid=False,
        reconstruction_latent_mode="sample",
        latent_denoising=LatentDenoisingTrainingConfig(enabled=True),
    )
    model.video_adversary = None

    def encode(
        _x: SparseTensor, *, normalize: bool, compute_image_feat: bool
    ) -> tuple[SparseTensor, None, SparseTensor]:
        assert normalize is True
        assert compute_image_feat is False
        return posterior_parameters, None, input_sparse

    def decode(latent: SparseTensor, *, training: bool) -> SimpleNamespace:
        assert training is True
        decoder_inputs.append(latent.feats)
        return SimpleNamespace(sample=latent)

    model.network = SimpleNamespace(
        encode=encode,
        decode=decode,
        use_decoder=True,
        use_quantizer=False,
        use_dual_latent=False,
        patch_size=(1, 1, 1),
        decoder_temporal_mode="bidirectional",
    )
    model.metric = None

    def compute_loss(**kwargs: object) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rec_list = kwargs["rec_list"]
        assert isinstance(rec_list, list)
        loss = rec_list[0].sum() * 0.0 + 1.0  # []
        return loss, {}

    model.loss_fn = compute_loss
    step_inputs = SimpleNamespace(
        feats=input_sparse.feats,
        task_type="image_rec_p1",
        runtime_task_type="image_rec_p1",
        x=input_sparse,
        x_input=input_sparse,
    )
    monkeypatch.setattr(executor, "_build_sparse_step_inputs", lambda *_args, **_kwargs: step_inputs)

    def select_latent(posterior: object) -> torch.Tensor:  # returns: [2,2]
        select_calls.append(posterior)
        return selected_latent

    def prepare_denoising_input(
        *,
        clean_latent: torch.Tensor,  # [2,2]
        latent_template: SparseTensor,
        generator: torch.Generator,
    ) -> tuple[SparseTensor, dict[str, torch.Tensor]]:
        assert clean_latent is selected_latent
        assert isinstance(generator, torch.Generator)
        denoising_inputs.append(clean_latent)
        return latent_template.replace(denoised_latent), {
            "level_mean": torch.tensor(0.2),  # []
            "clean_fraction": torch.tensor(0.0),  # []
        }

    monkeypatch.setattr(executor, "_select_reconstruction_latent", select_latent)
    monkeypatch.setattr(executor, "_prepare_latent_denoising_input", prepare_denoising_input)
    monkeypatch.setattr(sparse_utils, "sparse_to_img_list", lambda sparse, *_args, **_kwargs: [sparse.feats])
    monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", lambda tensors, _reference: tensors)

    def resize_and_crop(
        tensors: list[torch.Tensor],
        *,
        crop: str,
        crop_pos: object = None,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], None]:
        del crop_pos
        if crop == "random":
            return tensors, None
        return tensors

    monkeypatch.setattr(model_batch_module, "resize_and_crop", resize_and_crop)

    data_batch = _make_denoising_identity_batch()
    data_batch.update(
        {
            "feats": input_sparse.feats,
            "coords": input_sparse.coords,
        }
    )
    output, loss = executor.training_step(data_batch, iteration=7)

    assert len(select_calls) == 1
    assert denoising_inputs == [selected_latent]
    assert decoder_inputs == [denoised_latent]
    torch.testing.assert_close(loss, torch.tensor(1.0))
    torch.testing.assert_close(output["loss_dict"]["train-image_rec_p1/latent_denoising_level_mean"], torch.tensor(0.2))


def test_stateless_latent_denoising_replays_without_advancing_global_rng() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    clean_latent = torch.tensor([[1.5, 2.0], [0.5, -6.0]])  # [2,2]
    coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.int32)  # [2,4]
    latent_template = SparseTensor(feats=torch.zeros_like(clean_latent), coords=coords)  # [2,2]
    data_batch = _make_denoising_identity_batch()

    torch.manual_seed(17)
    global_state_before = torch.get_rng_state()  # [R]
    first_generator = executor._build_latent_denoising_generator(
        data_batch=data_batch,
        iteration=11,
        device=clean_latent.device,
    )
    first_latent, first_stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=first_generator,
    )
    global_state_after = torch.get_rng_state()  # [R]
    torch.testing.assert_close(global_state_after, global_state_before)

    torch.manual_seed(999)
    second_generator = executor._build_latent_denoising_generator(
        data_batch=data_batch,
        iteration=11,
        device=clean_latent.device,
    )
    second_latent, second_stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=second_generator,
    )

    torch.testing.assert_close(first_latent.feats, second_latent.feats, rtol=0.0, atol=0.0)
    torch.testing.assert_close(first_stats["level_mean"], second_stats["level_mean"], rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required to exercise batch device transfer.")
def test_stateless_latent_denoising_accepts_identity_tensors_after_cuda_transfer() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    data_batch = _make_denoising_identity_batch()
    for key in (
        "sample_rank",
        "sample_worker_id",
        "sample_epoch",
        "sample_index",
        "sample_resume_anchor_epoch",
        "sample_resume_anchor_index",
        "sample_resume_anchor_sample_offset",
    ):
        data_batch[key] = data_batch[key].cuda()

    identity = executor._latent_denoising_sample_identity(data_batch)

    assert identity["sample_rank"] == [0]
    assert identity["sample_worker_id"] == [1]
    assert identity["sample_index"] == [3]


@pytest.mark.parametrize(
    ("iteration", "sample_index", "accumulation_slot"),
    [(12, 3, 0), (11, 4, 0), (11, 3, 1)],
)
def test_stateless_latent_denoising_changes_with_replay_domain(
    iteration: int,
    sample_index: int,
    accumulation_slot: int,
) -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    clean_latent = torch.tensor([[1.5, 2.0], [0.5, -6.0]])  # [2,2]
    coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.int32)  # [2,4]
    latent_template = SparseTensor(feats=torch.zeros_like(clean_latent), coords=coords)  # [2,2]

    baseline_generator = executor._build_latent_denoising_generator(
        data_batch=_make_denoising_identity_batch(),
        iteration=11,
        device=clean_latent.device,
    )
    changed_generator = executor._build_latent_denoising_generator(
        data_batch=_make_denoising_identity_batch(
            sample_index=sample_index,
            accumulation_slot=accumulation_slot,
        ),
        iteration=iteration,
        device=clean_latent.device,
    )
    baseline_latent, _baseline_stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=baseline_generator,
    )
    changed_latent, _changed_stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=changed_generator,
    )

    assert not torch.equal(baseline_latent.feats, changed_latent.feats)


def test_stateless_latent_denoising_resume_replays_next_update_exactly() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    clean_latent = torch.tensor([[1.5, 2.0], [0.5, -6.0]])  # [2,2]
    coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.int32)  # [2,4]
    latent_template = SparseTensor(feats=torch.zeros_like(clean_latent), coords=coords)  # [2,2]
    data_batch = _make_denoising_identity_batch(sample_index=19, accumulation_slot=1)
    uninterrupted_parameter = nn.Parameter(torch.tensor([0.25, -0.75]))  # [2]
    resumed_parameter = nn.Parameter(uninterrupted_parameter.detach().clone())  # [2]
    uninterrupted_optimizer = torch.optim.SGD([uninterrupted_parameter], lr=0.1)
    resumed_optimizer = torch.optim.SGD([resumed_parameter], lr=0.1)

    torch.manual_seed(5)
    uninterrupted_generator = executor._build_latent_denoising_generator(
        data_batch=data_batch,
        iteration=23,
        device=clean_latent.device,
    )
    uninterrupted_latent, _uninterrupted_stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=uninterrupted_generator,
    )
    uninterrupted_loss = (uninterrupted_latent.feats * uninterrupted_parameter[None, :]).sum()  # []
    uninterrupted_loss.backward()
    uninterrupted_optimizer.step()

    torch.manual_seed(800)
    resumed_generator = executor._build_latent_denoising_generator(
        data_batch=data_batch,
        iteration=23,
        device=clean_latent.device,
    )
    resumed_latent, _resumed_stats = executor._prepare_latent_denoising_input(
        clean_latent=clean_latent,
        latent_template=latent_template,
        generator=resumed_generator,
    )
    resumed_loss = (resumed_latent.feats * resumed_parameter[None, :]).sum()  # []
    resumed_loss.backward()
    resumed_optimizer.step()

    torch.testing.assert_close(uninterrupted_latent.feats, resumed_latent.feats, rtol=0.0, atol=0.0)
    torch.testing.assert_close(uninterrupted_parameter, resumed_parameter, rtol=0.0, atol=0.0)


def test_stateless_latent_denoising_rejects_incomplete_sample_identity() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    data_batch = _make_denoising_identity_batch()
    del data_batch["sample_index"]

    with pytest.raises(ValueError, match="complete no-replacement sample identity"):
        executor._build_latent_denoising_generator(
            data_batch=data_batch,
            iteration=0,
            device=torch.device("cpu"),
        )


def test_latent_denoising_adds_no_checkpoint_state() -> None:
    model = _make_denoising_model(corruption_level=0.2)

    assert "_latent_denoising_mean" not in model.state_dict()
    assert "_latent_denoising_std" not in model.state_dict()
    assert list(model.parameters()) == []


def test_validation_video_full_field_emits_global_and_tail_summaries() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    model.config.latent_denoising.validation = LatentDenoisingValidationConfig(
        enabled=True,
        corruption_levels=(0.05, 0.2),
        task_type="tokenbench_480p",
        image_height=32,
        image_width=32,
        spatial_block_size=16,
        tail_fraction=0.25,
    )
    region = executor._latent_denoising_validation_region("tokenbench_480p")
    assert region is not None
    assert executor._latent_denoising_validation_region("imagenet_image_rec") is None

    target = torch.zeros(1, 2, 3, 32, 32)  # [1,T,3,H,W]
    clean = torch.full_like(target, 0.1)  # [1,T,3,H,W]
    noise0p2 = torch.full_like(target, 0.1)  # [1,T,3,H,W]
    noise0p2[:, :, :, :16, :16] = 0.3
    noise0p2[:, 0, :, :16, 16:] = 0.4

    summaries, tail_positions = executor._compute_latent_denoising_validation_summaries(
        target=target,
        clean_reconstruction=clean,
        noisy_reconstructions={"noise0p2": noise0p2},
        validation_region=region,
    )

    clean_global = summaries["__latent_denoising_clean_field_fullfield_mse"]
    stress_global = summaries["__latent_denoising_noise0p2_field_fullfield_mse"]
    stress_block_tail = summaries["__latent_denoising_noise0p2_field_fullfield_blocktail25pct_mse"]
    stress_block_max = summaries["__latent_denoising_noise0p2_field_fullfield_blockmax_mse"]
    stress_spatial_tail = summaries["__latent_denoising_noise0p2_field_fullfield_spatialtail25pct_mse"]
    sensitivity_global = summaries["__latent_denoising_noise0p2_sensitivity_field_fullfield_mse"]
    assert clean_global["sum"] / clean_global["count"] == pytest.approx(0.01)
    assert stress_global["sum"] / stress_global["count"] == pytest.approx(0.04875)
    assert stress_block_tail["sum"] / stress_block_tail["count"] == pytest.approx((0.16 + 0.09) / 2)
    assert stress_block_max["max"] == pytest.approx(0.16)
    assert stress_spatial_tail["sum"] / stress_spatial_tail["count"] == pytest.approx(0.09)
    assert sensitivity_global["sum"] / sensitivity_global["count"] == pytest.approx(0.02125)
    assert tail_positions["noise0p2"] == [0]


def test_validation_video_full_field_emits_each_explicit_curve_point() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    model.config.latent_denoising.validation = LatentDenoisingValidationConfig(
        enabled=True,
        corruption_levels=(0.05, 0.1, 0.2, 0.3, 0.4),
        metric_corruption_levels=(0.05, 0.1, 0.2, 0.3, 0.4),
        task_type="tokenbench_480p",
    )
    region = executor._latent_denoising_validation_region("tokenbench_480p")
    assert region is not None

    target = torch.zeros(1, 1, 3, 432, 768)  # [1,T,3,H,W]
    clean = torch.full_like(target, 0.1)  # [1,T,3,H,W]
    noisy_reconstructions = {
        executor._format_corruption_level(level): torch.full_like(target, level)
        for level in model.config.latent_denoising.validation.corruption_levels
    }  # {point: [1,T,3,432,768]}

    summaries, _tail_positions = executor._compute_latent_denoising_validation_summaries(
        target=target,
        clean_reconstruction=clean,
        noisy_reconstructions=noisy_reconstructions,
        validation_region=region,
    )

    assert executor._latent_denoising_validation_metric_labels() == (
        "noise0p05",
        "noise0p1",
        "noise0p2",
        "noise0p3",
        "noise0p4",
    )
    assert {
        key.removeprefix("__latent_denoising_").removesuffix("_field_fullfield_mse")
        for key in summaries
        if key.endswith("_field_fullfield_mse") and "_sensitivity_" not in key and "_clean_" not in key
    } == {"noise0p05", "noise0p1", "noise0p2", "noise0p3", "noise0p4"}


def test_validation_latent_full_field_detects_relocated_low_signal_position() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    model.config.latent_denoising.validation = LatentDenoisingValidationConfig(
        enabled=True,
        corruption_levels=(0.2,),
        task_type="tokenbench_480p",
        image_height=32,
        image_width=32,
        spatial_block_size=16,
        tail_fraction=0.25,
    )
    region = executor._latent_denoising_validation_region("tokenbench_480p")
    assert region is not None
    coords = torch.tensor(  # [4,5]
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
        ],
        dtype=torch.int32,
    )
    means = torch.tensor([[0.01], [1.0], [1.0], [1.0]])  # [4,1]
    log_variances = torch.tensor([[0.0], [-10.0], [-10.0], [-10.0]])  # [4,1]
    moments = SparseTensor(feats=torch.cat((means, log_variances), dim=1), coords=coords)  # [4,2]

    summaries, low_signal_positions = executor._compute_latent_denoising_validation_latent_summaries(moments, region)

    low_tail = summaries["__latent_denoising_latent_fullfield_signal_lowtail_to_median_ratio"]
    minimum = summaries["__latent_denoising_latent_fullfield_signal_min_to_median_ratio"]
    posterior_tail = summaries["__latent_denoising_latent_fullfield_posterior_to_signal_tail_ratio"]
    assert low_tail["sum"] / low_tail["count"] == pytest.approx(0.01)
    assert minimum["sum"] / minimum["count"] == pytest.approx(0.01)
    assert posterior_tail["sum"] / posterior_tail["count"] == pytest.approx(100.0)
    assert low_signal_positions == [0]


@pytest.mark.parametrize("invalid_row,invalid_column", [(-1, 2), (0, 2), (2, -2)])
def test_validation_latent_full_field_rejects_per_axis_coordinate_overflow(
    invalid_row: int,
    invalid_column: int,
) -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    model.config.latent_denoising.validation = LatentDenoisingValidationConfig(
        enabled=True,
        corruption_levels=(0.2,),
        task_type="tokenbench_480p",
        image_height=32,
        image_width=32,
        spatial_block_size=16,
        tail_fraction=0.25,
    )
    region = executor._latent_denoising_validation_region("tokenbench_480p")
    assert region is not None
    coords = torch.tensor(  # [5,5]
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, invalid_row, invalid_column, 0],
        ],
        dtype=torch.int32,
    )
    means = torch.ones(5, 1)  # [5,1]
    log_variances = torch.full((5, 1), -10.0)  # [5,1]
    moments = SparseTensor(feats=torch.cat((means, log_variances), dim=1), coords=coords)  # [5,2]

    with pytest.raises(ValueError, match="coordinates lie outside the configured full-field grid"):
        executor._compute_latent_denoising_validation_latent_summaries(moments, region)


def test_validation_builds_corrupted_mean_variants_without_timestep_conditioning() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    model.config.latent_denoising.validation = LatentDenoisingValidationConfig(
        enabled=True,
        corruption_levels=(0.05, 0.2),
        noise_seed=17,
        task_type="tokenbench_480p",
    )
    posterior_mean = torch.tensor([[1.5, 2.0], [0.5, -6.0]])  # [2,2]
    coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.int32)  # [2,4]
    latent_template = SparseTensor(feats=posterior_mean, coords=coords)  # [2,2]

    latent_variants = executor._build_latent_denoising_validation_variants(
        latent_template,
        sample_key="sample-a",
        chunk_start=14,
    )

    assert set(latent_variants) == {"noise0p05", "noise0p2"}
    low_noise_delta = latent_variants["noise0p05"].feats - posterior_mean  # [N,C]
    high_noise_delta = latent_variants["noise0p2"].feats - posterior_mean  # [N,C]
    torch.testing.assert_close(high_noise_delta, low_noise_delta * 4.0)


def test_validation_noise_uses_training_noise_standard_deviation() -> None:
    model = _make_denoising_model(corruption_level=0.2)
    executor = TokenizerExecutor(model)
    normalized_clean = torch.zeros(2, 2)  # [N,C]

    unit_noise = executor._build_latent_denoising_validation_noise(
        normalized_clean,
        sample_key="sample-a",
        chunk_start=14,
    )  # [N,C]
    model.config.latent_denoising.noise_std = 3.0
    scaled_noise = executor._build_latent_denoising_validation_noise(
        normalized_clean,
        sample_key="sample-a",
        chunk_start=14,
    )  # [N,C]

    torch.testing.assert_close(scaled_noise, 3.0 * unit_noise)
