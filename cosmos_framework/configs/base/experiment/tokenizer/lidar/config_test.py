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

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from cosmos_framework.runtime.io.tokenizer.lidar_paths import R105_B1800_V1P2_CHECKPOINT
from cosmos_framework.runtime.manifests.lidar_tokenizer_v0 import (
    DEFAULT_NETWORK_CONFIG as V0_NETWORK_CONFIG,
)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    (
        "recipe",
        "semantic_width",
        "model_width",
        "max_range",
        "window_width",
        "patch_size",
        "compression",
        "latent",
        "precision",
        "validity_weight",
    ),
    [
        ("lidar_v1_r105_b1800", 1800, 1808, 100.0, 23, (2, 4), (8, 16), (16, 113), "float16", 0.1),
        ("lidar_v1_r105_b3600", 3600, 3600, 100.0, 45, (2, 4), (8, 16), (16, 225), "float16", 0.1),
        # V1.1: symmetric 8x8 on a 1800-wide canvas.
        ("lidar_v1_r105_b1800_symmetric", 1800, 1800, 100.0, 45, (2, 2), (8, 8), (16, 225), "float16", 0.1),
        # V1.2: V1.1's patch and window, a fourth level for symmetric 16x16.
        # Also the only recipe off float16, and the only one at LiDARGen's
        # unit validity weight; see the dedicated tests below for why.
        ("lidar_v1p2_r105_b1800", 1800, 1808, 100.0, 45, (2, 2), (16, 16), (8, 113), "float32", 1.0),
    ],
)
def test_range_bin_ablation_recipe(
    recipe: str,
    semantic_width: int,
    model_width: int,
    max_range: float,
    window_width: int,
    patch_size: tuple[int, int],
    compression: tuple[int, int],
    latent: tuple[int, int],
    precision: str,
    validity_weight: float,
) -> None:
    module = importlib.import_module(
        f"cosmos_framework.configs.base.experiment.tokenizer.lidar.{recipe}"
    )
    config = module.make_config()

    # The LR ramp has to span the run whatever its length, or training ends at
    # a rate the schedule never meant it to reach. Lengths themselves are
    # pinned per recipe below.
    assert config.scheduler["total_steps"] == config.trainer.max_iter
    assert config.trainer.seed == 42
    assert config.checkpoint.load_path is None
    projection = config.model.config.range_projection
    assert projection.semantic_width == semantic_width
    assert projection.model_width == model_width
    assert config.model.config.precision == precision
    assert config.model.config.loss.validity_weight == validity_weight
    assert config.model.config.loss.range_weight == 1.0
    assert config.model.config.loss.intensity_weight == 1.0
    assert projection.min_range_m == 5.0
    assert projection.max_range_m == max_range
    network = config.model.config.network
    assert tuple(network.resolution) == (128, model_width)
    assert tuple(network.window_size) == (5, window_width)
    assert tuple(network.patch_size) == patch_size
    merge_factor = 2 ** (len(network.depths) - 1)
    assert tuple(int(size) * merge_factor for size in network.patch_size) == compression
    assert (128 // compression[0], model_width // compression[1]) == latent
    # One dilation per level, one temporal flag per merge, and 1x temporal.
    assert len(network.num_heads) == len(network.depths)
    assert len(network.dilation) == len(network.depths)
    assert len(network.temporal_downsample) == len(network.depths) - 1
    assert not any(network.temporal_downsample)
    train_data = config.dataloader_train.dataloader_cfg
    assert train_data.range_projection.semantic_width == semantic_width
    assert train_data.range_projection.model_width == model_width


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "recipe",
    [
        "lidar_transformer_vae",
        "lidar_v1_r105_b1800",
        "lidar_v1_r105_b3600",
        "lidar_v1_r105_b1800_symmetric",
        "lidar_v1p2_r105_b1800",
    ],
)
def test_recipe_serializes_to_yaml(recipe: str, tmp_path: Path) -> None:
    """Every recipe must survive the config dump the trainer does on startup.

    ``Trainer.__init__`` writes this YAML before a single step runs, so a node
    it cannot rewrite takes the job down after the dataloaders and the process
    group are already up -- minutes into a launch, and on every rank at once.
    Embedding a frozen attrs instance directly does exactly that; the recipes
    build ``LidarRangeProjectionConfig`` lazily to stay writable here.
    """
    from cosmos_framework.configs.core.lazy import LazyConfig

    config = importlib.import_module(
        f"cosmos_framework.configs.base.experiment.tokenizer.lidar.{recipe}"
    ).make_config()

    LazyConfig.save_yaml(config, str(tmp_path / "config.yaml"))

    assert (tmp_path / "config.yaml").read_text().strip()


@pytest.mark.L0
@pytest.mark.CPU
def test_only_the_v1p2_recipe_uses_the_lidargen_objective() -> None:
    """V1.2 takes LiDARGen's whole objective; the V1 ablations keep their own.

    Pinned as a pair so the comparison stays controlled: if any of these leaked
    into the V1 ablations, their results would no longer be the baseline V1.2
    is measured against. The four settings move together on purpose -- the
    geometric terms carry LiDARGen's reductions, so reconstruction has to
    reduce its way too, and the doubled recon weight is what restores range to
    the unit weight its color term carries once the channel blend halves it.
    """
    baseline = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1_r105_b1800"
    ).make_config()
    v1p2 = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1p2_r105_b1800"
    ).make_config()

    assert (baseline.model.config.loss.point_weight, baseline.model.config.loss.gradient_weight) == (0.0, 0.0)
    assert baseline.model.config.loss.recon_reduction == "masked_mean"
    assert (baseline.model.config.loss.recon_weight, baseline.model.config.loss.validity_weight) == (1.0, 0.1)

    assert (v1p2.model.config.loss.point_weight, v1p2.model.config.loss.gradient_weight) == (1.0, 1.0)
    assert v1p2.model.config.loss.recon_reduction == "masked_mean_all_rays"
    assert (v1p2.model.config.loss.recon_weight, v1p2.model.config.loss.validity_weight) == (2.0, 1.0)
    # Equal channel weights, so the blend divides by 2 and recon_weight=2.0
    # leaves range at 1.0 -- LiDARGen's color weight.
    assert v1p2.model.config.loss.range_weight == v1p2.model.config.loss.intensity_weight == 1.0

    assert v1p2.job.name == "lidar_v1p2_r105_b1800"
    assert v1p2.job.group != baseline.job.group


@pytest.mark.L0
@pytest.mark.CPU
def test_only_the_v1p2_recipe_warm_starts_and_it_keeps_v0s_shape() -> None:
    """V1.2 continues from its own published checkpoint, and its shape is what fits.

    The warm start is tolerant by design: it copies what agrees, resamples
    azimuth embeddings, and silently leaves the rest at its initialized value.
    So the checkpoint and the three shape-determining settings are pinned
    together because they are one fact -- change the patch or the level count
    and the checkpoint stops fitting, leaving nearly the whole network randomly
    initialized instead of failing. Those settings coincide with V0's, which is
    what let the first run start from V0 at all; V1.1 could not stand in even
    then, having three levels and so half the bottleneck width this needs.
    """
    baseline = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1_r105_b1800"
    ).make_config()
    v1p2 = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1p2_r105_b1800"
    ).make_config()

    assert baseline.model.config.init_from_checkpoint is None
    assert v1p2.model.config.init_from_checkpoint == R105_B1800_V1P2_CHECKPOINT

    for setting in ("patch_size", "depths", "num_heads", "window_size"):
        assert list(v1p2.model.config.network[setting]) == list(V0_NETWORK_CONFIG[setting]), setting


@pytest.mark.L0
@pytest.mark.CPU
def test_v1p2_avoids_float16_because_no_gradient_scaler_guards_it() -> None:
    """V1.2 runs in float32; float16 sent it to NaN and it could not recover.

    The trainer carries no gradient scaler, so nothing detects a non-finite
    gradient and skips that step -- the first float16 overflow is written into
    the weights permanently. Pinned with the scaler setting because the two are
    only safe together in this combination.
    """
    baseline = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1_r105_b1800"
    ).make_config()
    v1p2 = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1p2_r105_b1800"
    ).make_config()

    assert v1p2.model.config.precision == "float32"
    assert not v1p2.trainer.grad_scaler_args["enabled"]
    # The V1 ablations are deliberately left as they were published.
    assert baseline.model.config.precision == "float16"


@pytest.mark.L0
@pytest.mark.CPU
def test_v1p2_runs_a_short_schedule_and_the_v1_ablations_keep_the_long_one() -> None:
    """V1.2 trains 30k where the V1 ablations train 300k.

    It can be short because the warm start hands it a trained transformer
    stack, so the iterations go on the new range view, the fresh patch
    embedding and output head, and the geometric terms. The V1 ablations are
    from scratch and stay at 300k, which also keeps them comparable to each
    other -- the whole point of that group.
    """
    for recipe in (
        "lidar_v1_r105_b1800",
        "lidar_v1_r105_b3600",
        "lidar_v1_r105_b1800_symmetric",
    ):
        config = importlib.import_module(
            f"cosmos_framework.configs.base.experiment.tokenizer.lidar.{recipe}"
        ).make_config()
        assert config.trainer.max_iter == 300_000, recipe

    v1p2 = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1p2_r105_b1800"
    ).make_config()

    assert v1p2.trainer.max_iter == 30_000
    # Warmup is absolute, so a shorter run gives up resolution on it. Pinned so
    # a further cut cannot quietly leave the run with a warmup worth a tenth of
    # training, nor with too few iterates to choose what to publish from.
    assert v1p2.scheduler["warmup_steps"] == 1_000
    assert v1p2.trainer.max_iter // v1p2.checkpoint.save_iter >= 6


@pytest.mark.L0
@pytest.mark.CPU
def test_v1p2_continues_at_a_tenth_of_the_ablation_learning_rate() -> None:
    """Two measurements, both against a larger rate, in opposite directions.

    Gradient clipping offers no protection because ``max_grad_norm`` 1.0 is
    already saturated, which leaves this value as the entire step size. Upward:
    square-root scaling to 2.8e-4 for the 16-node launch diverged outright,
    0.35 at iteration 2900 to 5.3 at 3050 and still 1.2 at 5750. At the
    ablations' own 1e-4, continuing from the 60k iterate instead
    walked it off its minimum -- recon loss climbed with the warmup ramp from
    0.095 to 0.230 and settled near 0.14, worse than it began. Pinned in both
    directions so neither argument gets re-derived and re-applied.
    """
    v1p2 = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1p2_r105_b1800"
    ).make_config()

    assert v1p2.optimizer["lr"] == pytest.approx(1e-5)
    assert v1p2.scheduler["end_lr"] == pytest.approx(1e-6)
    # The decade of decay the ablations use, kept: only the starting point moved.
    assert v1p2.scheduler["end_lr"] / v1p2.optimizer["lr"] == pytest.approx(0.1)

    # The ablations are a published, mutually comparable group. Their rate is
    # part of that, so the new parameters must not have moved it.
    for recipe in (
        "lidar_v1_r105_b1800",
        "lidar_v1_r105_b3600",
        "lidar_v1_r105_b1800_symmetric",
    ):
        config = importlib.import_module(
            f"cosmos_framework.configs.base.experiment.tokenizer.lidar.{recipe}"
        ).make_config()
        assert config.optimizer["lr"] == pytest.approx(1e-4), recipe
        assert config.scheduler["end_lr"] == pytest.approx(1e-5), recipe


@pytest.mark.L0
@pytest.mark.CPU
def test_ema_comes_with_the_callback_that_updates_it() -> None:
    """Tracking averaged weights takes two settings that are useless apart.

    The model builds the tracker from ``ema.enabled``, but ``EMAModelCallback``
    is what advances it, so enabling one alone either checkpoints an average
    frozen at step 0 or trips the callback's assertion that a model with EMA
    off has no ``ema`` attribute -- and this model always defines one. Only
    V1.2 opts in; the V1 ablations were published without it.
    """
    baseline = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1_r105_b1800"
    ).make_config()
    v1p2 = importlib.import_module(
        "cosmos_framework.configs.base.experiment.tokenizer.lidar.lidar_v1p2_r105_b1800"
    ).make_config()

    assert v1p2.model.config.ema.enabled
    # A power-EMA relative width, not a fixed decay: the window it asks for is
    # a fraction of the steps taken, so it neither carries the warm start nor
    # depends on this recipe's ``max_iter``.
    assert v1p2.model.config.ema.s == 0.1
    assert "ema" in v1p2.trainer.callbacks

    assert not baseline.model.config.ema.enabled
    assert "ema" not in baseline.trainer.callbacks
