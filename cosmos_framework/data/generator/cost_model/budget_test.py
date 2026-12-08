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

"""Tests for the packer's iteration-time ceiling.

Run with::

    PYTHONPATH=. pytest -v projects/cosmos3/cosmos3/cost_model/budget_test.py
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from cosmos_framework.data.generator.cost_model.budget import (
    IterationTimeBudget,
    IterationTimeBudgetConfig,
)
from cosmos_framework.data.generator.cost_model.estimator import TokenCostModel

# A deliberately simple cost model: linear in each stream, no attention terms, so the
# expected seconds of any batch can be written down by hand. The fixed cost is per
# rank, as the config states it, so it needs no scaling to become a duration.
C0_PER_RANK = 0.8
F_PER_SAMPLE = 0.002
D_UND_TOKEN = 60.0e-6
E_GEN_TOKEN = 70.0e-6


def linear_config(**overrides: Any) -> IterationTimeBudgetConfig:
    """Config for the hand-checkable linear cost model above."""
    values: dict[str, Any] = {
        "iteration_time_target": 3.0,
        "fixed_gpu_sec_per_step": C0_PER_RANK,
        "fixed_gpu_sec_per_sample": F_PER_SAMPLE,
        "gpu_sec_per_und_token": D_UND_TOKEN,
        "gpu_sec_per_gen_token": E_GEN_TOKEN,
    }
    values.update(overrides)
    return IterationTimeBudgetConfig(**values)


@pytest.mark.L0
@pytest.mark.CPU
class TestConfigResolution:
    def test_no_target_means_no_budget(self) -> None:
        assert IterationTimeBudgetConfig().build() is None
        assert not IterationTimeBudgetConfig().enabled

    def test_explicit_coefficients_are_carried_through(self) -> None:
        budget = linear_config().build()

        assert budget is not None
        assert budget.cost_model.fixed_sec_per_step_per_rank == C0_PER_RANK
        assert budget.cost_model.gpu_sec_per_gen_token == E_GEN_TOKEN
        assert budget.cost_model.source == "config"

    def test_the_configured_fixed_cost_is_taken_as_already_being_per_rank(self) -> None:
        """The reason the config needs no world size: the division happened upstream.

        A model built from a config carries a world size of one, which is the scale
        its fixed cost is expressed at rather than a claim about where the benchmark
        ran. Any other value here would divide a number that has already been
        divided.
        """
        budget = linear_config().build()

        assert budget is not None
        assert budget.cost_model.world_size == 1
        assert budget.fixed_seconds == pytest.approx(C0_PER_RANK)

    def test_a_target_without_a_cost_model_is_refused(self) -> None:
        # Silently pricing every sample at zero would leave the target permanently
        # unreached, which looks like the feature working rather than failing.
        with pytest.raises(ValueError, match="no cost model was given"):
            IterationTimeBudgetConfig(iteration_time_target=3.0).build()

    def test_a_calibration_and_explicit_coefficients_cannot_both_win(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            linear_config(calibration="somewhere.json").build()

    def test_calibration_must_be_a_path_or_paths(self) -> None:
        # ``calibration`` is typed Any so that OmegaConf can wrap this config, so the
        # check the annotation used to make has to happen here.
        with pytest.raises(ValueError, match="must be a path or a sequence of paths"):
            IterationTimeBudgetConfig(iteration_time_target=3.0, calibration=3.0).build()

    def test_calibration_reads_the_same_from_a_string_a_list_or_a_listconfig(self) -> None:
        # A list of paths written in an experiment config reaches the dataclass as a
        # ListConfig, so the private helper is exercised directly rather than through
        # build(), which would need the calibration files to exist.
        assert IterationTimeBudgetConfig(calibration="a.json")._calibration_paths() == ["a.json"]
        assert IterationTimeBudgetConfig(calibration=["a.json", "b.json"])._calibration_paths() == [
            "a.json",
            "b.json",
        ]
        listconfig = OmegaConf.create(["a.json", "b.json"])
        assert IterationTimeBudgetConfig(calibration=listconfig)._calibration_paths() == ["a.json", "b.json"]

    def test_the_config_survives_omegaconf_wrapping(self) -> None:
        # An experiment that holds an instance of this config, rather than the kwargs for
        # LazyCall to build one from, makes OmegaConf wrap it. OmegaConf refuses a union
        # that contains a container, which turned a union-typed field here into an import
        # error for the whole cosmos3 config tree.
        wrapped = DictConfig(content={"budget": IterationTimeBudgetConfig()}, flags={"allow_objects": True})

        assert wrapped.budget.calibration is None

    def test_target_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            linear_config(iteration_time_target=0.0).build()

    def test_a_fixed_cost_on_its_own_is_a_cost_model(self) -> None:
        """Enough to price a batch, since the fixed cost is what the target reserves.

        Worth pinning because the fixed cost is the one configured coefficient whose
        value is not the fitted field of the same name, so it is the one that could
        fall out of the check for "any coefficient at all" and leave a target
        silently unpriced.
        """
        budget = IterationTimeBudgetConfig(iteration_time_target=3.0, fixed_gpu_sec_per_step=0.5).build()

        assert budget is not None
        assert budget.fixed_seconds == pytest.approx(0.5)


@pytest.mark.L0
@pytest.mark.CPU
class TestProjection:
    def test_the_configured_fixed_cost_is_reserved_verbatim(self) -> None:
        # c0 is the optimizer step and collectives, which every rank runs at the same
        # time, so what a rank waits for is a share of the GPU-second total. The config
        # states that share, so nothing here divides anything.
        budget = linear_config().build()

        assert budget is not None
        assert budget.fixed_seconds == pytest.approx(C0_PER_RANK)

    def test_nothing_about_the_training_scale_enters_the_budget(self) -> None:
        """Portability made structural: there is no rank count here to get wrong.

        Everything the budget works in is seconds on one GPU, so one built from a
        four-rank calibration prices a batch identically on four ranks and on four
        thousand. A field for the training world size is what regressing to
        ``c0 / this_job's_ranks`` would need, so its absence is the invariant.
        """
        assert {field.name for field in fields(IterationTimeBudget)} == {"cost_model", "iteration_time_target"}

    def test_a_sample_is_priced_the_same_however_the_step_cost_was_set(self) -> None:
        # The rank that owns a sample is the one that spends time on it, so a
        # per-sample GPU-second is already a per-rank second and needs no conversion,
        # whatever the step's own fixed cost happens to be.
        cheap = linear_config(fixed_gpu_sec_per_step=0.1).build()
        dear = linear_config(fixed_gpu_sec_per_step=2.0).build()

        assert cheap is not None and dear is not None
        assert cheap.sample_seconds(500, 4000) == pytest.approx(dear.sample_seconds(500, 4000))

    def test_sample_seconds_matches_the_cost_model_marginal(self) -> None:
        budget = linear_config().build()
        assert budget is not None

        expected = F_PER_SAMPLE + D_UND_TOKEN * 500 + E_GEN_TOKEN * 4000

        assert budget.sample_seconds(500, 4000) == pytest.approx(expected)

    def test_projection_adds_the_fixed_cost_to_the_packed_samples(self) -> None:
        budget = linear_config().build()
        assert budget is not None

        assert budget.projected_seconds(1.25) == pytest.approx(C0_PER_RANK + 1.25)

    def test_hitting_the_target_exactly_still_fits(self) -> None:
        # The target is a ceiling the packer may reach, not one it must stay under.
        # The seconds here are exact in binary so the boundary is the boundary.
        budget = IterationTimeBudget(
            cost_model=TokenCostModel(gpu_sec_per_gen_token=1.0e-3),
            iteration_time_target=1.0,
        )

        assert budget.has_room_for(packed_sample_seconds=0.75, sample_seconds=0.25)
        assert not budget.has_room_for(packed_sample_seconds=0.75, sample_seconds=0.5)

    def test_the_fixed_cost_eats_into_the_room_for_samples(self) -> None:
        budget = IterationTimeBudget(
            cost_model=TokenCostModel(fixed_gpu_sec_per_step=0.5),
            iteration_time_target=1.0,
        )

        assert budget.has_room_for(packed_sample_seconds=0.25, sample_seconds=0.25)
        assert not budget.has_room_for(packed_sample_seconds=0.375, sample_seconds=0.25)
