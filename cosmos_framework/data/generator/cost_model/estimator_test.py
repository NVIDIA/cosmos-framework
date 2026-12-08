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

"""Tests for the split understanding/generation token cost model.

The fit is the part of the cost model most able to fail quietly: it will always
return coefficients, and wrong ones still produce a plausible-looking price. So
these tests build steps from KNOWN coefficients and check they come back, rather
than asserting on hand-computed prices.

The five-coefficient form has a second quiet failure mode on top of that. Three
of its columns are constant unless the sweep varies caption length, and a
least-squares solve against a rank-deficient design still returns numbers --
arbitrary ones, since infinitely many coefficient vectors fit equally well. So
identifiability gets as much test coverage here as accuracy does.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.data.generator.cost_model.estimator import (
    BucketMeasurement,
    Calibration,
    FlopFlags,
    TokenCostModel,
    descriptor_from_hf_text_config,
    dtypes_from_model,
    estimate,
    fit_token_cost_model,
)
from cosmos_framework.data.generator.cost_model.spec import SampleSpec

# Coefficients the synthetic steps are generated from, in the same ballpark as a
# real GB200 measurement so the fit's conditioning is exercised realistically:
# E/B puts the generation crossover at 25k tokens, near the 8B model's.
#
# D below E and A below B are the physics the split model exists to express.
# Understanding tokens run forward-only through a frozen tower and pay no VAE
# encode, so they cost less per token; and their attention is causal, so it
# covers half the area per token that generation's does. C sits between A and B
# for the same reason: the cross quadrant is attended in one direction only.
# F is set so that it is a real share of a small sample's price -- about 30% of a
# 480p still here -- because that is the regime where getting it wrong matters and
# where it competes with the understanding terms.
C0_PER_STEP = 0.4000
F_PER_SAMPLE = 5.0e-4
A_UND_AREA = 4.0e-11
B_GEN_AREA = 8.0e-11
C_CROSS_AREA = 6.0e-11
D_UND_TOKEN = 0.7e-6
E_GEN_TOKEN = 2.0e-6

ALL_COEFFICIENTS = TokenCostModel(
    fixed_gpu_sec_per_step=C0_PER_STEP,
    fixed_gpu_sec_per_sample=F_PER_SAMPLE,
    gpu_sec_per_und_area=A_UND_AREA,
    gpu_sec_per_gen_area=B_GEN_AREA,
    gpu_sec_per_cross_area=C_CROSS_AREA,
    gpu_sec_per_und_token=D_UND_TOKEN,
    gpu_sec_per_gen_token=E_GEN_TOKEN,
)

# A tiny dense architecture, only so ``estimate`` has a descriptor to compute
# diagnostic FLOPs from. Cost never depends on it.
TINY_TEXT_CONFIG = {
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "intermediate_size": 256,
    "vocab_size": 1000,
}


def video_spec(frames: int, resolution: str = "480", text_tokens: int = 512) -> SampleSpec:
    return SampleSpec(modality="video", resolution=resolution, num_pixel_frames=frames, text_tokens=text_tokens)


def image_spec(resolution: str = "480", text_tokens: int = 512) -> SampleSpec:
    return SampleSpec(modality="image", resolution=resolution, num_pixel_frames=1, text_tokens=text_tokens)


def true_step_gpu_sec(spec: SampleSpec, samples_per_step: float) -> float:
    """Step time under the known coefficients: ``c0`` once, the rest per sample."""
    return ALL_COEFFICIENTS.predict_step_gpu_sec(spec.text_tokens, spec.gen_tokens, samples_per_step)


def synthetic_step(spec: SampleSpec, samples_per_step: float, world_size: int = 4) -> BucketMeasurement:
    """A measurement whose step time is exactly the known model's prediction.

    Keys carry both sweep axes, mirroring the benchmark's own labelling, so that
    one shape measured at several caption lengths does not collapse to one entry.
    """
    gpu_sec_per_step = true_step_gpu_sec(spec, samples_per_step)
    return BucketMeasurement(
        name=f"{spec.name}@txt{spec.text_tokens}@bs{samples_per_step}",
        spec=spec,
        steps=10,
        samples_per_step=samples_per_step,
        sec_per_step=gpu_sec_per_step / world_size,
        gpu_sec_per_sample=gpu_sec_per_step / samples_per_step,
        flops_per_sample=0.0,
        achieved_tflops_per_gpu=0.0,
        world_size=world_size,
    )


def calibration_from(measurements: list[BucketMeasurement]) -> Calibration:
    return Calibration(
        model_name="synthetic",
        device_name="GB200",
        peak_tflops_per_gpu=2250.0,
        world_size=4,
        gpus_per_node=4,
        descriptor_fields=descriptor_from_hf_text_config(TINY_TEXT_CONFIG)._asdict(),
        flags=FlopFlags(),
        measurements={m.name: m for m in measurements},
    )


def full_sweep() -> list[BucketMeasurement]:
    """A sweep that identifies all seven terms.

    Three axes, and each is load-bearing. Clip length moves ``y``, caption length
    moves ``x``, and batch size is what separates the two constants -- crossed
    with caption length rather than run at one, because ``F`` and ``D`` cannot be
    told apart from a batch ladder at a single ``x``.
    """
    return [
        synthetic_step(video_spec(frames, text_tokens=text_tokens), samples_per_step)
        for frames in (5, 17, 33, 61, 121, 181, 241, 297)
        for text_tokens in (64, 256, 512, 1024, 2048)
        for samples_per_step in (1, 4)
    ]


def frames_only_sweep() -> list[BucketMeasurement]:
    """A sweep at one fixed caption length -- the shape of the first real calibration."""
    return [synthetic_step(video_spec(frames), 1) for frames in (5, 17, 33, 61, 121, 181, 241, 297)]


class TestDesignColumns:
    @pytest.mark.L0
    @pytest.mark.CPU
    def test_areas_sum_per_sample_rather_than_squaring_the_packed_total(self) -> None:
        """Packed samples do not attend across boundaries, so all three areas are block-diagonal."""
        spec = video_spec(121)
        measurement = synthetic_step(spec, samples_per_step=4)
        und = float(spec.text_tokens)
        gen = float(spec.gen_tokens)

        assert measurement.und_area_per_step == pytest.approx(4 * und**2)
        assert measurement.gen_area_per_step == pytest.approx(4 * gen**2)
        assert measurement.cross_area_per_step == pytest.approx(4 * und * gen)
        # The wrong answers, kept explicit: an area of the packed total would be
        # 4x larger here and would grow as the square of the batch.
        assert measurement.gen_area_per_step != pytest.approx((4 * gen) ** 2)
        assert measurement.cross_area_per_step != pytest.approx((4 * und) * (4 * gen))

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_three_areas_tile_the_attended_part_of_the_mask(self) -> None:
        """The quadrants add up to less than the full square, and that gap is the point.

        A single quadratic in the packed length would charge ``(x+y)**2``, which
        is ``x**2 + y**2 + 2xy`` -- it counts the cross quadrant TWICE, once in
        each direction, when generation attends over the text but never the
        reverse. The three columns here count it once.
        """
        spec = video_spec(17)
        measurement = synthetic_step(spec, samples_per_step=1)
        und = float(spec.text_tokens)
        gen = float(spec.gen_tokens)
        tiled = measurement.und_area_per_step + measurement.gen_area_per_step + measurement.cross_area_per_step

        assert tiled == pytest.approx(und**2 + gen**2 + und * gen)
        assert tiled < (und + gen) ** 2
        assert tiled > gen**2

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_per_sample_constant_column_counts_samples_not_steps(self) -> None:
        """``F`` scales with the batch and ``c0`` does not -- the whole basis for telling them apart."""
        spec = video_spec(17)
        one = synthetic_step(spec, samples_per_step=1)
        four = synthetic_step(spec, samples_per_step=4)

        assert one.samples_per_step == 1
        assert four.samples_per_step == 4
        assert four.gpu_sec_per_step - one.gpu_sec_per_step == pytest.approx(
            3 * ALL_COEFFICIENTS.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens)
        )


class TestIdentifiability:
    """What the fit is allowed to claim, given what the sweep actually varied."""

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_recovers_all_seven_coefficients_when_all_axes_vary(self) -> None:
        model = fit_token_cost_model(calibration_from(full_sweep()))

        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP, rel=1e-5)
        assert model.fixed_gpu_sec_per_sample == pytest.approx(F_PER_SAMPLE, rel=1e-5)
        assert model.gpu_sec_per_und_area == pytest.approx(A_UND_AREA, rel=1e-5)
        assert model.gpu_sec_per_gen_area == pytest.approx(B_GEN_AREA, rel=1e-5)
        assert model.gpu_sec_per_cross_area == pytest.approx(C_CROSS_AREA, rel=1e-5)
        assert model.gpu_sec_per_und_token == pytest.approx(D_UND_TOKEN, rel=1e-5)
        assert model.gpu_sec_per_gen_token == pytest.approx(E_GEN_TOKEN, rel=1e-5)
        assert model.und_identifiable
        assert len(model.fitted_terms) == 7
        assert model.max_residual_fraction < 1e-9

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_separates_the_cross_quadrant_from_generation_self_attention(self) -> None:
        """The reason for freeing ``C``, stated as something the fit can get wrong.

        The earlier form charged one coefficient over ``(x + y)*y``, which forces
        ``C == B``. Here they are generated a factor of 1.33 apart, so a fit that
        still tied them could not reproduce both.
        """
        model = fit_token_cost_model(calibration_from(full_sweep()))

        assert C_CROSS_AREA != B_GEN_AREA
        assert model.gpu_sec_per_cross_area == pytest.approx(C_CROSS_AREA, rel=1e-5)
        assert model.gpu_sec_per_cross_area != pytest.approx(model.gpu_sec_per_gen_area, rel=1e-3)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_fixed_batch_size_cannot_separate_the_two_constants(self) -> None:
        """``F`` is exactly what a sweep at one batch size cannot see.

        With every step holding the same number of samples, the intercept column
        and the per-sample column are proportional, so ``c0 + n*F`` is one number
        and no evidence divides it. The fit must decline to split it rather than
        return an arbitrary pair that reproduces the step times just as well.

        Caption length varies freely here, so this is not about the understanding
        terms: they come back measured. It is the constants alone that collapse.
        """
        fixed_batch = [
            synthetic_step(video_spec(frames, text_tokens=text_tokens), 4)
            for frames in (5, 17, 33, 61, 121, 181, 241, 297)
            for text_tokens in (64, 256, 512, 1024, 2048)
        ]
        model = fit_token_cost_model(calibration_from(fixed_batch))

        assert "F_per_sample" not in model.fitted_terms
        assert model.fixed_gpu_sec_per_sample == 0.0
        assert model.und_identifiable
        # The lumped constant lands in c0, which is why step time still comes out
        # exact even though F was never recovered.
        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP + 4 * F_PER_SAMPLE, rel=1e-5)
        assert model.max_residual_fraction < 1e-9

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_both_axes_need_not_be_crossed_for_the_constants_to_separate(self) -> None:
        """A batch ladder at one caption length is enough, given captions elsewhere.

        Worth pinning down because it is easy to assume otherwise. The per-sample
        column is proportional to the ``x`` column on the batch-ladder rows, but
        the caption rows fix ``D`` independently, and that is all it takes -- the
        design is full rank and well conditioned. So the expensive cross product
        of batch size and caption length is not required, and what makes ``F``
        hard to pin down on real measurements is noise, not the design.
        """
        batch_ladder_at_one_caption = [
            synthetic_step(video_spec(frames, text_tokens=512), samples_per_step)
            for frames in (5, 17, 33, 61, 121, 181, 241, 297)
            for samples_per_step in (1, 2, 4)
        ]
        captions_at_one_batch = [
            synthetic_step(video_spec(frames, text_tokens=text_tokens), 1)
            for frames in (5, 17, 33, 61, 121, 181, 241, 297)
            for text_tokens in (64, 256, 1024, 2048)
        ]
        model = fit_token_cost_model(calibration_from(batch_ladder_at_one_caption + captions_at_one_batch))

        assert len(model.fitted_terms) == 7
        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP, rel=1e-4)
        assert model.fixed_gpu_sec_per_sample == pytest.approx(F_PER_SAMPLE, rel=1e-4)
        assert model.gpu_sec_per_und_token == pytest.approx(D_UND_TOKEN, rel=1e-4)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_ties_D_to_E_when_the_caption_never_varies(self) -> None:
        """The failure this guard exists for.

        With ``x`` and the batch both fixed, the intercept, the per-sample column
        and both understanding columns are four constants -- perfectly collinear.
        An unguarded solve would return numbers for ``A``, ``D`` and ``F`` anyway,
        and they would be arbitrary. The fit must not report them as measured.

        What it does instead is tie ``D`` to ``E``, charging understanding tokens
        at the generation rate. Chosen over dropping them because dropping puts
        their cost in ``c0``, which incremental pricing never charges; see
        :meth:`test_tying_brackets_the_true_price_from_above`.
        """
        model = fit_token_cost_model(calibration_from(frames_only_sweep()))

        assert not model.und_identifiable
        assert model.gpu_sec_per_und_area == 0.0
        assert model.fixed_gpu_sec_per_sample == 0.0
        assert model.gpu_sec_per_und_token > 0.0
        assert model.gpu_sec_per_und_token == model.gpu_sec_per_gen_token
        assert "tied to E" in model.source
        assert model.distinct_und_tokens == 1

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_tying_beats_dropping_but_no_longer_bounds_the_price_from_above(self) -> None:
        """Why tying is still the chosen fallback, and what it stopped guaranteeing.

        Tying and dropping are indistinguishable by fit quality -- at fixed ``x``
        and fixed batch the two designs span the same subspace, so they reproduce
        the measured step times identically. Neither is therefore "more accurate"
        in any way the data can show; they differ only in where the understanding
        cost is booked, and since incremental pricing charges the per-token rate
        and not ``c0``, that decides whether a still is priced at all. Tying keeps
        more of the truth in the price, so it remains the better default.

        What it no longer is, is an upper bound. That argument rested on
        ``0 <= D <= E``, so charging understanding tokens at the generation rate
        could only overcharge. It is still true as far as it goes, but the same
        degenerate sweep also loses ``F`` entirely -- a per-sample floor that
        incremental pricing would have charged and now does not. The two biases
        have opposite signs and neither dominates in general, so the net is
        UNSIGNED. Both halves are asserted here; the sum deliberately is not.
        """
        tied = fit_token_cost_model(calibration_from(frames_only_sweep()))
        still = image_spec("480")
        truth = ALL_COEFFICIENTS.marginal_gpu_sec(still.text_tokens, still.gen_tokens)

        # What dropping would have quoted: the same fit with D zeroed and its cost
        # left in c0, where the incremental price never sees it.
        dropped = TokenCostModel(
            fixed_gpu_sec_per_step=tied.fixed_gpu_sec_per_step,
            gpu_sec_per_gen_token=tied.gpu_sec_per_gen_token,
            gpu_sec_per_gen_area=tied.gpu_sec_per_gen_area,
        )

        assert dropped.marginal_gpu_sec(still.text_tokens, still.gen_tokens) < truth
        assert tied.marginal_gpu_sec(still.text_tokens, still.gen_tokens) > dropped.marginal_gpu_sec(
            still.text_tokens, still.gen_tokens
        )
        # Overcharging the understanding rate, which pushes the price up.
        assert tied.gpu_sec_per_und_token > D_UND_TOKEN
        # And losing F, which pulls it down. This is the term that broke the bound.
        assert tied.fixed_gpu_sec_per_sample == 0.0
        assert F_PER_SAMPLE > 0.0

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_tying_and_dropping_fit_the_measured_steps_equally_well(self) -> None:
        """The rank deficiency, stated as an observable.

        If these two ever disagreed on step time, one of them would be a better
        description of the hardware and the fit should prefer it on evidence. They
        do not, which is why the choice has to be made on physical grounds instead.
        """
        measurements = frames_only_sweep()
        tied = fit_token_cost_model(calibration_from(measurements))
        dropped_c0 = tied.fixed_gpu_sec_per_step + tied.gpu_sec_per_und_token * 512
        dropped = TokenCostModel(
            fixed_gpu_sec_per_step=dropped_c0,
            gpu_sec_per_gen_token=tied.gpu_sec_per_gen_token,
            gpu_sec_per_gen_area=tied.gpu_sec_per_gen_area,
        )

        for measurement in measurements:
            spec = measurement.spec
            assert dropped.predict_step_gpu_sec(
                spec.text_tokens, spec.gen_tokens, measurement.samples_per_step
            ) == pytest.approx(
                tied.predict_step_gpu_sec(spec.text_tokens, spec.gen_tokens, measurement.samples_per_step), rel=1e-12
            )

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_degraded_fit_still_reproduces_every_step_it_was_fitted_to(self) -> None:
        """Degrading costs no accuracy on measured STEP TIME.

        At fixed ``x`` and batch 1 the tied design spans the same subspace as the
        full one restricted to that data, so it reproduces every measured step
        exactly. Which is precisely what makes step-time accuracy a poor guide
        here: an exact fit can still misprice, because what changed is which term
        the understanding cost was booked to, and incremental pricing charges some
        terms and not others.
        """
        measurements = frames_only_sweep()
        model = fit_token_cost_model(calibration_from(measurements))

        assert model.max_residual_fraction < 1e-9
        for measurement in measurements:
            predicted = model.predict_step_gpu_sec(
                measurement.spec.text_tokens, measurement.spec.gen_tokens, measurement.samples_per_step
            )
            assert predicted == pytest.approx(measurement.gpu_sec_per_step, rel=1e-9)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_tied_fit_overcharges_the_understanding_stream_and_says_where(self) -> None:
        """Exact on step time, biased on price -- the residual cost of tying.

        Charging understanding tokens at the generation rate overcharges them,
        since they are forward-only through a frozen tower. The bias lands
        entirely on the understanding share of a sample, so a long clip barely
        notices and a still is dear.
        """
        model = fit_token_cost_model(calibration_from(frames_only_sweep()))
        clip = video_spec(297)
        still = image_spec("480")

        def error(spec: SampleSpec) -> float:
            quoted = model.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens)
            return quoted / ALL_COEFFICIENTS.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens) - 1

        assert error(still) > error(clip)
        assert abs(error(clip)) < 0.05
        assert model.extrapolates_und(4096)
        assert not model.extrapolates_und(512)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_batch_sweep_recovers_the_understanding_cost_without_varying_the_caption(self) -> None:
        """The cheaper partial fix, and worth knowing before re-running a sweep.

        Varying the batch at a fixed caption separates the per-sample
        understanding cost from the intercept, because it scales with the batch
        and the intercept does not. What it cannot do is separate the terms that
        are all constant at one caption length -- ``A``, ``D`` and ``F`` all scale
        with the batch and nothing else, so they collapse into a single per-sample
        rate, and ``C`` folds into ``E`` for the same reason.

        The collapsed rate is exactly right at that caption length and wrong
        everywhere else, which is the price of not sweeping the caption.
        """
        measurements = [
            synthetic_step(video_spec(frames), size)
            for frames in (5, 17, 33, 61, 121, 181, 241, 297)
            for size in (1, 2, 4, 8)
        ]

        model = fit_token_cost_model(calibration_from(measurements))
        spec = video_spec(121)

        assert model.und_identifiable
        assert "A_und_area" not in model.fitted_terms
        assert "F_per_sample" not in model.fitted_terms
        assert "C_cross_area" not in model.fitted_terms
        # Everything constant at x=512, divided by 512 to become an "und rate".
        assert model.gpu_sec_per_und_token == pytest.approx(
            D_UND_TOKEN + A_UND_AREA * 512 + F_PER_SAMPLE / 512, rel=1e-5
        )
        # And the cross term, which at fixed x is indistinguishable from linear y.
        assert model.gpu_sec_per_gen_token == pytest.approx(E_GEN_TOKEN + C_CROSS_AREA * 512, rel=1e-5)
        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP, rel=1e-5)
        assert model.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens) == pytest.approx(
            ALL_COEFFICIENTS.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens), rel=1e-5
        )

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_two_caption_lengths_identify_the_linear_term_but_not_the_area(self) -> None:
        """Two points determine a line, not a parabola.

        Two caption lengths are nonetheless enough for the cross term, since it
        moves with ``y`` as well and the clip axis is well covered.
        """
        measurements = [
            synthetic_step(video_spec(frames, text_tokens=text_tokens), 1)
            for frames in (5, 17, 33, 61, 121, 181, 241, 297)
            for text_tokens in (256, 2048)
        ]

        model = fit_token_cost_model(calibration_from(measurements))

        assert model.distinct_und_tokens == 2
        assert "A_und_area" not in model.fitted_terms
        assert model.gpu_sec_per_und_area == 0.0
        assert model.gpu_sec_per_cross_area == pytest.approx(C_CROSS_AREA, rel=1e-4)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_batch_axis_alone_identifies_the_fixed_cost(self) -> None:
        """Holding the shape fixed and moving the batch isolates c0 from the rest.

        Only ``c0`` -- with one shape, every per-sample term collapses into a
        single rate, ``F`` included, and the fit is left with an intercept and one
        slope. That is why this leaves ``c0`` exact and claims nothing else.
        """
        spec = video_spec(121)
        measurements = [synthetic_step(spec, size) for size in (1, 2, 4, 8)]

        model = fit_token_cost_model(calibration_from(measurements))

        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP, rel=1e-6)
        # One shape cannot separate the linear from the quadratic generation
        # term, so the fit must not claim a curvature it could not have seen.
        assert model.distinct_gen_tokens == 1
        assert "B_gen_area" not in model.fitted_terms
        assert "F_per_sample" not in model.fitted_terms

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_never_returns_a_negative_coefficient(self) -> None:
        """Efficiency drift can push the unconstrained solve negative.

        Short steps are launch- and bandwidth-bound, so they retire tokens more
        slowly per unit of work than long ones. Fitted against a concave curve
        an area term can come out negative, which would mean longer sequences run
        faster. Whatever the fit does about that, it must not report one.
        """
        # Concave in tokens: cost grows like sqrt(L), the opposite of quadratic.
        measurements = []
        for frames in (5, 17, 33, 61, 121, 181, 241, 297):
            spec = video_spec(frames)
            measurement = synthetic_step(spec, 1)
            measurement.sec_per_step = (0.4 + 0.02 * spec.total_tokens**0.5) / measurement.world_size
            measurements.append(measurement)

        model = fit_token_cost_model(calibration_from(measurements))

        assert model.fixed_gpu_sec_per_step >= 0.0
        assert model.fixed_gpu_sec_per_sample >= 0.0
        assert model.gpu_sec_per_und_area >= 0.0
        assert model.gpu_sec_per_gen_area >= 0.0
        assert model.gpu_sec_per_cross_area >= 0.0
        assert model.gpu_sec_per_und_token >= 0.0
        assert model.gpu_sec_per_gen_token >= 0.0

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_reports_unfitted_for_an_empty_calibration(self) -> None:
        model = fit_token_cost_model(calibration_from([]))

        assert model.fitted_terms == ()
        assert model.num_points == 0
        assert model.marginal_gpu_sec(512, 10_000) == 0.0
        assert "no usable measurements" in model.source

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_keeps_a_fixed_cost_that_dominates_every_measured_step(self) -> None:
        """On short clips the fixed cost really is most of the step.

        Clamping ``c0`` to some fraction of the shortest step would look like
        prudence but would push the difference into the per-token terms, which
        then overprice every long clip. These steps are almost all fixed cost and
        the fit has to say so.
        """
        measurements = [synthetic_step(video_spec(frames), 1) for frames in (5, 9, 13)]

        model = fit_token_cost_model(calibration_from(measurements))

        # Not exactly c0: at one batch size F cannot be told from c0 and lands in
        # it, and the leftover of tying D to E settles there too. Within a fraction
        # of a percent of c0 + F here. What this test is really about is that the
        # result is not CLAMPED down towards the shortest step.
        shortest = min(m.gpu_sec_per_step for m in measurements)
        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP + F_PER_SAMPLE, rel=0.01)
        assert model.fixed_gpu_sec_per_step > 0.9 * shortest


class TestAFloorTheDataPutsBelowZero:
    """``c0`` at or below zero is pinned there, and the rest of the design is kept.

    This is the ordinary state of a benchmark run without the parameter update: the
    update is most of what a per-step floor consists of, so with it skipped least
    squares lands ``c0`` a hair either side of nothing. Every rung of ``_DESIGNS``
    has an intercept, so treating that as grounds to degrade walks the ladder all
    the way to the single tied linear rate at the bottom -- which cannot express
    attention, and so overprices short clips and underprices long ones by half. A
    real 51-step calibration did exactly that before this was handled.
    """

    @staticmethod
    def sweep_with_floor(c0_per_step: float) -> list[BucketMeasurement]:
        """The full sweep's shapes, timed under a model whose only change is ``c0``.

        Batches of 100 and 400 rather than 1 and 4, so that no step is mostly floor.
        With the synthetic coefficients a single sample costs under a millisecond
        against a ``c0`` of 400, and shifting the floor in such a sweep would drive
        the short steps to zero and past it, which tests the row filter rather than
        the fit.
        """
        model = replace(ALL_COEFFICIENTS, fixed_gpu_sec_per_step=c0_per_step)
        return [
            replace(
                synthetic_step(spec, samples_per_step),
                sec_per_step=model.predict_step_gpu_sec(spec.text_tokens, spec.gen_tokens, samples_per_step) / 4,
            )
            for frames in (5, 17, 33, 61, 121, 181, 241, 297)
            for text_tokens in (64, 256, 512, 1024, 2048)
            for spec in [video_spec(frames, text_tokens=text_tokens)]
            for samples_per_step in (100, 400)
        ]

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_floor_below_zero_is_pinned_at_zero_and_said_to_be(self) -> None:
        model = fit_token_cost_model(calibration_from(self.sweep_with_floor(-0.05)))

        assert model.fixed_gpu_sec_per_step == 0.0
        assert "c0_per_step" not in model.fitted_terms
        assert "c0_per_step pinned to zero" in model.source

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_pinning_keeps_every_token_term_and_moves_the_shortfall_into_F(self) -> None:
        """Where the absent floor goes matters as much as that it is gone.

        It lands in the per-sample constant, which is the nearest thing to it in the
        design, and leaves the curvature and both linear rates exactly as measured.
        That is the difference between a model that misprices a still slightly and
        one that misprices every long clip by half.
        """
        model = fit_token_cost_model(calibration_from(self.sweep_with_floor(-0.05)))

        assert "DE_shared_linear" not in model.fitted_terms
        assert model.gpu_sec_per_gen_area == pytest.approx(B_GEN_AREA, rel=1e-6)
        assert model.gpu_sec_per_gen_token == pytest.approx(E_GEN_TOKEN, rel=1e-6)
        assert model.gpu_sec_per_und_token == pytest.approx(D_UND_TOKEN, rel=1e-6)
        assert model.und_identifiable
        assert model.r_squared > 0.9999
        # The shortfall, and only it: 0.05 GPU-s of floor spread over the samples of
        # the steps that no longer charge it.
        assert 0 < model.fixed_gpu_sec_per_sample < F_PER_SAMPLE

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_floor_of_zero_is_simply_fitted_as_zero(self) -> None:
        """Nothing to pin: zero is inside the constraint, not outside it."""
        model = fit_token_cost_model(calibration_from(self.sweep_with_floor(0.0)))

        assert model.fixed_gpu_sec_per_step == pytest.approx(0.0, abs=1e-12)
        assert model.fixed_gpu_sec_per_sample == pytest.approx(F_PER_SAMPLE, rel=1e-6)
        assert model.gpu_sec_per_gen_area == pytest.approx(B_GEN_AREA, rel=1e-6)


class TestPoolingCalibrations:
    """Pooling separate runs is how the caption axis gets covered affordably.

    A clip-length curve wants every resolution tier; identifying the understanding
    coefficients needs a few caption lengths at a handful of shapes. Crossing them
    wholesale pays for rows that add nothing, so the two are measured separately
    and pooled.
    """

    @staticmethod
    def write(tmp_path: Path, name: str, measurements: list[BucketMeasurement], **overrides: object) -> Path:
        calibration = replace(calibration_from(measurements), **overrides)
        path = tmp_path / name
        calibration.save(path)
        return path

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_pooling_a_caption_sweep_onto_a_frames_curve_identifies_everything(self, tmp_path: Path) -> None:
        """The point of the feature: neither run alone can do this.

        The frames curve has one caption length, so it cannot see the understanding
        terms. The caption sweep covers three shapes, too few to pin the generation
        curvature on its own. Together they identify all five token terms.

        Not ``F`` though, and it is worth being clear why: both runs used one batch
        size, so pooling them adds caption lengths but no batch variation, and the
        per-sample constant stays welded to the per-step one. Six of seven.
        """
        frames = self.write(tmp_path, "frames.json", frames_only_sweep())
        captions = self.write(
            tmp_path,
            "captions.json",
            [synthetic_step(video_spec(f, text_tokens=t), 1) for f in (17, 61, 181) for t in (64, 256, 1024, 2048)],
        )

        alone = fit_token_cost_model(Calibration.load_all([frames]))
        pooled = fit_token_cost_model(Calibration.load_all([frames, captions]))

        assert not alone.und_identifiable
        assert pooled.und_identifiable
        assert len(pooled.fitted_terms) == 6
        assert "F_per_sample" not in pooled.fitted_terms
        assert pooled.gpu_sec_per_und_area == pytest.approx(A_UND_AREA, rel=1e-5)
        assert pooled.gpu_sec_per_gen_area == pytest.approx(B_GEN_AREA, rel=1e-5)
        assert pooled.gpu_sec_per_cross_area == pytest.approx(C_CROSS_AREA, rel=1e-5)
        assert pooled.gpu_sec_per_und_token == pytest.approx(D_UND_TOKEN, rel=1e-5)
        assert pooled.gpu_sec_per_gen_token == pytest.approx(E_GEN_TOKEN, rel=1e-5)
        # Every step held one sample, so the intercept carries c0 + F.
        assert pooled.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP + F_PER_SAMPLE, rel=1e-5)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_repeated_shape_is_kept_as_evidence_rather_than_overwritten(self, tmp_path: Path) -> None:
        """Two measurements of one shape are two data points, not a name clash."""
        first = self.write(tmp_path, "first.json", frames_only_sweep())
        second = self.write(tmp_path, "second.json", frames_only_sweep())

        pooled = Calibration.load_all([first, second])

        assert len(pooled.measurements) == 2 * len(frames_only_sweep())
        # Every measurement still answers to its own key, so nothing was silently
        # dropped by the merge.
        assert all(name == measurement.name for name, measurement in pooled.measurements.items())

    @pytest.mark.L0
    @pytest.mark.CPU
    @pytest.mark.parametrize(
        "field_name,value",
        [
            ("model_name", "a-different-model"),
            ("device_name", "H100"),
            ("world_size", 8),
            ("peak_tflops_per_gpu", 989.0),
            ("measured_optimizer_step", False),
            ("precision", "float32"),
            ("fsdp_master_dtype", "bfloat16"),
            ("fsdp_reduce_dtype", "bfloat16"),
        ],
    )
    def test_refuses_to_pool_runs_whose_step_times_are_not_comparable(
        self, tmp_path: Path, field_name: str, value: object
    ) -> None:
        """Silently pooling these would fit a machine that never existed.

        ``c0`` scales with the collectives, so a different world size alone makes
        the fixed cost incomparable even for identical shapes. Timing the parameter
        update in one run but not the other is the same hazard reached differently:
        one intercept would be fitted to two fixed costs and land between them. A
        compute precision is worse than either, being the one thing here that scales
        every coefficient rather than just the intercept.
        """
        first = self.write(tmp_path, "first.json", frames_only_sweep())
        second = self.write(tmp_path, "second.json", frames_only_sweep(), **{field_name: value})

        with pytest.raises(ValueError, match=field_name):
            Calibration.load_all([first, second])

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_single_file_pools_to_itself(self, tmp_path: Path) -> None:
        path = self.write(tmp_path, "only.json", frames_only_sweep())

        pooled = Calibration.load_all([path])

        assert len(pooled.measurements) == len(frames_only_sweep())
        assert "pooled_from" not in pooled.metadata

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_rejects_an_empty_file_list(self) -> None:
        with pytest.raises(ValueError, match="No calibration files"):
            Calibration.load_all([])


class TestSkippingTheParameterUpdate:
    """Benchmarking without the optimizer step, which is the benchmark's default.

    The update is elementwise over parameters, so it costs the same whatever the
    batch held: a constant added to every step time. These tests pin the
    consequence that makes the flag safe to use -- that a constant shift lands
    entirely in ``c0`` and leaves the per-token coefficients alone -- because the
    whole justification for the flag rests on it.

    The absent EMA average is the same shift arrived at differently -- it too is
    elementwise over parameters -- so what these tests establish for the update holds
    for it too, and is not repeated below. Unlike the update it is never timed by any
    run, so there is no with-EMA fit to compare against and nothing for a calibration
    to record about it.
    """

    @staticmethod
    def without_update(measurements: list[BucketMeasurement], update_gpu_sec: float) -> list[BucketMeasurement]:
        """The same sweep as measured by a run that skipped the update."""
        return [
            replace(
                measurement,
                sec_per_step=measurement.sec_per_step - update_gpu_sec / measurement.world_size,
            )
            for measurement in measurements
        ]

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_skipping_the_update_moves_c0_and_nothing_else(self) -> None:
        update_gpu_sec = 0.15

        with_update = fit_token_cost_model(calibration_from(full_sweep()))
        without = fit_token_cost_model(calibration_from(self.without_update(full_sweep(), update_gpu_sec)))

        assert without.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP - update_gpu_sec, rel=1e-5)
        # Including F: the update is per-step work, so it must not disturb the
        # per-SAMPLE constant either, which is the subtler half of the claim.
        assert without.fixed_gpu_sec_per_sample == pytest.approx(with_update.fixed_gpu_sec_per_sample, rel=1e-6)
        assert without.gpu_sec_per_und_area == pytest.approx(with_update.gpu_sec_per_und_area, rel=1e-6)
        assert without.gpu_sec_per_gen_area == pytest.approx(with_update.gpu_sec_per_gen_area, rel=1e-6)
        assert without.gpu_sec_per_cross_area == pytest.approx(with_update.gpu_sec_per_cross_area, rel=1e-6)
        assert without.gpu_sec_per_und_token == pytest.approx(with_update.gpu_sec_per_und_token, rel=1e-6)
        assert without.gpu_sec_per_gen_token == pytest.approx(with_update.gpu_sec_per_gen_token, rel=1e-6)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_incremental_price_is_unchanged_but_the_new_step_price_is_not(self) -> None:
        """Why the flag is cheap for default pricing and not for the alternatives.

        Incremental pricing never charges ``c0``, so it is untouched. A sample that
        forces a step of its own does charge it, and is understated by exactly the
        update it never paid for.
        """
        update_gpu_sec = 0.15
        spec = video_spec(121)
        without = fit_token_cost_model(calibration_from(self.without_update(full_sweep(), update_gpu_sec)))

        assert without.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens) == pytest.approx(
            ALL_COEFFICIENTS.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens), rel=1e-5
        )
        assert without.new_step_gpu_sec(spec.text_tokens, spec.gen_tokens) == pytest.approx(
            ALL_COEFFICIENTS.new_step_gpu_sec(spec.text_tokens, spec.gen_tokens) - update_gpu_sec, rel=1e-5
        )

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_calibrations_written_before_the_flag_existed_read_as_having_stepped(self, tmp_path: Path) -> None:
        """Those runs all included the update, so an absent key must not read as false.

        Reading it as false would understate their ``c0`` by the update they did pay
        for, and would let one of them pool with a run that genuinely skipped it.
        """
        path = tmp_path / "legacy.json"
        payload = calibration_from(frames_only_sweep()).to_dict()
        del payload["measured_optimizer_step"]
        path.write_text(json.dumps(payload))

        loaded = Calibration.load(path)

        assert loaded.measured_optimizer_step

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_calibration_written_before_the_dtypes_were_recorded_reads_as_the_defaults(self, tmp_path: Path) -> None:
        """And so still pools with a run measured today.

        No cosmos3 experiment overrides any of the three, so reading an absent key
        as the config default says what the run almost certainly did. Reading it as
        unknown instead would be more cautious and less useful: every older
        calibration would then refuse to pool with a new one over a difference that
        is not there.
        """
        path = tmp_path / "legacy.json"
        payload = calibration_from(frames_only_sweep()).to_dict()
        for key in ("precision", "fsdp_master_dtype", "fsdp_reduce_dtype"):
            del payload[key]
        path.write_text(json.dumps(payload))

        loaded = Calibration.load(path)

        assert loaded.precision == "bfloat16"
        assert loaded.fsdp_master_dtype == "float32"
        assert loaded.fsdp_reduce_dtype == "float32"
        current = tmp_path / "current.json"
        calibration_from(frames_only_sweep()).save(current)
        assert len(Calibration.load_all([path, current]).measurements) == 2 * len(frames_only_sweep())


class TestReadingTheDtypesOffAModel:
    """What a calibration records about the arithmetic it measured."""

    @staticmethod
    def model(precision: str, master: str, reduce: str | None) -> SimpleNamespace:
        parallelism = SimpleNamespace(fsdp_master_dtype=master, fsdp_reduce_dtype=reduce)
        return SimpleNamespace(config=SimpleNamespace(precision=precision, parallelism=parallelism))

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_reads_all_three_as_configured(self) -> None:
        assert dtypes_from_model(self.model("bfloat16", "float32", "bfloat16")) == (
            "bfloat16",
            "float32",
            "bfloat16",
        )

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_an_unset_reduce_dtype_is_recorded_as_the_master_it_follows(self) -> None:
        """``None`` is not a dtype the collective can run in.

        FSDP resolves it to the master dtype, so recording the placeholder would
        leave two calibrations looking equal when one had been given the master
        explicitly and the other had inherited it.
        """
        assert dtypes_from_model(self.model("bfloat16", "float32", None))[2] == "float32"


class TestTokenCostModelArithmetic:
    @pytest.mark.L0
    @pytest.mark.CPU
    def test_generation_crossover_is_where_the_two_generation_terms_are_equal(self) -> None:
        model = TokenCostModel(gpu_sec_per_gen_token=E_GEN_TOKEN, gpu_sec_per_gen_area=B_GEN_AREA)

        crossover = model.crossover_gen_tokens

        assert crossover == pytest.approx(E_GEN_TOKEN / B_GEN_AREA)
        assert E_GEN_TOKEN * crossover == pytest.approx(B_GEN_AREA * crossover**2)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_two_streams_are_priced_at_different_rates(self) -> None:
        """The expressiveness a single quadratic in ``x + y`` does not have.

        Two samples with the same packed length but a different split between the
        streams must cost differently, because a caption token is cheaper than a
        latent and attends over less.
        """
        text_heavy = ALL_COEFFICIENTS.marginal_gpu_sec(8_000, 2_000)
        latent_heavy = ALL_COEFFICIENTS.marginal_gpu_sec(2_000, 8_000)

        assert latent_heavy > text_heavy
        # A model that only saw the packed total would be forced to call these
        # equal, so this gap is exactly what the split buys.
        assert latent_heavy / text_heavy > 1.5

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_marginal_cost_is_independent_of_what_shares_the_step(self) -> None:
        """The property that makes the model composable."""
        spec = video_spec(121)

        alone = ALL_COEFFICIENTS.predict_step_gpu_sec(spec.text_tokens, spec.gen_tokens, 1) - C0_PER_STEP
        shared = (ALL_COEFFICIENTS.predict_step_gpu_sec(spec.text_tokens, spec.gen_tokens, 5) - C0_PER_STEP) / 5

        assert alone == pytest.approx(shared)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_fit_records_the_scale_it_measured_c0_over(self) -> None:
        """Without it, ``c0`` is a GPU-second total that no clock ever showed.

        It is the one coefficient with a rank count baked into it: the per-sample
        terms are borne by whichever single rank owns the sample, while ``c0`` was
        paid by all of them at once.
        """
        model = fit_token_cost_model(calibration_from(full_sweep()))

        assert model.world_size == 4
        assert model.fixed_sec_per_step_per_rank == pytest.approx(model.fixed_gpu_sec_per_step / 4)
        assert model.fixed_gpu_sec_per_step == pytest.approx(C0_PER_STEP, rel=1e-6)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_per_rank_fixed_cost_reconstructs_the_clock_each_step_was_timed_on(self) -> None:
        """Closing the loop back to the seconds the benchmark actually observed.

        Only ``c0`` is divided by the scale; the samples a rank owns are charged to
        it in full. Getting either half wrong shows up here as a factor of the world
        size, which is precisely the error that reusing a fit at another scale used
        to make.
        """
        measurements = full_sweep()
        model = fit_token_cost_model(calibration_from(measurements))

        for measurement in measurements:
            samples_on_one_rank = measurement.samples_per_step / measurement.world_size
            predicted_wall_sec = model.fixed_sec_per_step_per_rank + samples_on_one_rank * model.marginal_gpu_sec(
                measurement.spec.text_tokens, measurement.spec.gen_tokens
            )

            assert predicted_wall_sec == pytest.approx(measurement.sec_per_step, rel=1e-6)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_flags_shapes_outside_the_measured_range_on_either_axis(self) -> None:
        model = TokenCostModel(
            gpu_sec_per_gen_token=E_GEN_TOKEN, und_token_range=(64, 2_048), gen_token_range=(1_000, 30_000)
        )

        assert not model.extrapolates(512, 12_000)
        assert model.extrapolates(512, 70_000)
        assert model.extrapolates(4_096, 12_000)


class TestIncrementalCost:
    """The model is meant to answer "what does one more sample cost?".

    That question only has a batch-independent answer because both attention
    passes are bounded by the sample, so adding a sample introduces no cross terms
    with the samples already in the step. These tests pin that property down,
    since it is the whole reason a single per-sample price is meaningful.
    """

    @staticmethod
    def step_gpu_sec(model: TokenCostModel, shapes: list[tuple[int, int]]) -> float:
        """Whole-step cost for an arbitrary, possibly heterogeneous batch of ``(x, y)``."""
        return model.fixed_gpu_sec_per_step + sum(model.marginal_gpu_sec(und, gen) for und, gen in shapes)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_adding_a_sample_costs_the_same_however_full_the_batch_already_is(self) -> None:
        added = (512, 12_090)

        # An almost-empty step, and one already carrying ~340k tokens of mixed
        # shapes -- far more than a real packing budget would allow.
        nearly_empty = [(64, 60)]
        crowded = [(2_048, 69_000), (512, 29_250), (256, 5_010)] + [(512, 12_090)] * 20

        for batch in (nearly_empty, crowded):
            delta = self.step_gpu_sec(ALL_COEFFICIENTS, [*batch, added]) - self.step_gpu_sec(ALL_COEFFICIENTS, batch)
            assert delta == pytest.approx(ALL_COEFFICIENTS.marginal_gpu_sec(*added), rel=1e-9)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_a_sample_that_forces_a_new_step_pays_the_fixed_cost_too(self) -> None:
        """The one place the incremental cost jumps: a batch at its token budget."""
        und, gen = 512, 12_090

        assert ALL_COEFFICIENTS.new_step_gpu_sec(und, gen) == pytest.approx(
            ALL_COEFFICIENTS.marginal_gpu_sec(und, gen) + C0_PER_STEP
        )
        assert ALL_COEFFICIENTS.new_step_gpu_sec(und, gen) > ALL_COEFFICIENTS.marginal_gpu_sec(und, gen)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_per_sample_constant_is_charged_incrementally_and_c0_is_not(self) -> None:
        """The two constants part company here, which is the reason for having both.

        A sample joining an existing step brings its own ``F`` but escapes ``c0``.
        Get this backwards and every small sample is priced as if it were free.
        """
        added = (512, 60)
        batch = [(512, 12_090)] * 4
        delta = self.step_gpu_sec(ALL_COEFFICIENTS, [*batch, added]) - self.step_gpu_sec(ALL_COEFFICIENTS, batch)

        assert delta == pytest.approx(ALL_COEFFICIENTS.marginal_gpu_sec(*added))
        assert delta > F_PER_SAMPLE
        # On a shape this small the per-sample floor is most of the price, which is
        # exactly the regime where dropping F would misprice worst.
        assert F_PER_SAMPLE / delta > 0.5

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_the_quoted_price_charges_no_share_of_the_per_step_cost(self) -> None:
        """There is one price, the incremental one, and c0 is not spread into it.

        The alternative -- dividing c0 over an assumed step size -- would make the
        quote depend on a number nobody measured, so the only place a whole c0 is
        charged is the new-step bound.
        """
        calibration = calibration_from(full_sweep())
        spec = video_spec(121)

        priced = estimate(spec, calibration)

        assert priced.marginal_gpu_sec_per_sample == pytest.approx(
            ALL_COEFFICIENTS.marginal_gpu_sec(spec.text_tokens, spec.gen_tokens), rel=1e-4
        )
        assert priced.gpu_hours_per_sample == pytest.approx(priced.marginal_gpu_sec_per_sample / 3600.0)
        assert priced.new_step_gpu_sec_per_sample == pytest.approx(
            priced.marginal_gpu_sec_per_sample + C0_PER_STEP, rel=1e-4
        )

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_pricing_needs_no_step_size_to_be_resolvable(self) -> None:
        """A calibration with no measurements at all still prices a shape."""
        calibration = calibration_from([])
        calibration.measurements = {}

        priced = estimate(video_spec(121), calibration)

        assert priced.marginal_gpu_sec_per_sample == 0.0
        assert priced.measured_marginal_gpu_sec_per_sample is None


class TestEstimate:
    @pytest.mark.L0
    @pytest.mark.CPU
    def test_prices_a_measured_shape_with_no_residual(self) -> None:
        """On exact data the fit must reproduce the measurement it was fitted to."""
        calibration = calibration_from(full_sweep())

        priced = estimate(video_spec(121), calibration)

        assert priced.residual_fraction == pytest.approx(0.0, abs=1e-6)
        assert priced.gpu_hours_per_sample == pytest.approx(priced.marginal_gpu_sec_per_sample / 3600.0)
        assert not priced.extrapolated_tokens

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_finds_the_measurement_for_the_right_caption_length(self) -> None:
        """One shape measured at several caption lengths must not be conflated.

        Bucket names share a stem across the caption axis, so matching by name
        would compare a 64-token-caption estimate against a 2048-token
        measurement and report the difference as fit error.
        """
        calibration = calibration_from(full_sweep())

        for text_tokens in (64, 512, 2048):
            priced = estimate(video_spec(121, text_tokens=text_tokens), calibration)
            assert priced.residual_fraction == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_prices_a_shape_that_was_never_measured(self) -> None:
        """The point of a continuous model: no bucket lookup required."""
        calibration = calibration_from(full_sweep())
        unmeasured = video_spec(201, text_tokens=777)

        priced = estimate(unmeasured, calibration)

        expected = ALL_COEFFICIENTS.marginal_gpu_sec(unmeasured.text_tokens, unmeasured.gen_tokens)
        assert priced.marginal_gpu_sec_per_sample == pytest.approx(expected, rel=1e-5)
        assert priced.measured_marginal_gpu_sec_per_sample is None
        assert priced.residual_fraction is None

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_quadratic_share_grows_with_clip_length(self) -> None:
        calibration = calibration_from(full_sweep())

        short = estimate(video_spec(5), calibration)
        long = estimate(video_spec(297), calibration)

        assert short.quadratic_fraction < long.quadratic_fraction
        assert long.quadratic_fraction > 0.5
        # Cost per token is not constant -- that is the whole reason for the area terms.
        assert long.marginal_gpu_sec_per_sample / long.total_tokens > (
            1.5 * short.marginal_gpu_sec_per_sample / short.total_tokens
        )

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_understanding_share_dominates_a_still_and_vanishes_on_a_long_clip(self) -> None:
        """Where the split actually changes a price.

        A 480p still carries fewer generation tokens than caption tokens, so a
        fifth of its cost is the understanding stream plus the whole cross area --
        and a majority of it once the caption gets long. A 297-frame clip drowns it
        out entirely, which is why the single-quadratic model got away with
        ignoring the distinction on a video-only sweep.

        The thresholds sit lower than the streams alone would imply because ``F``
        takes a share of every sample and belongs to neither stream, so und% and
        gen% do not sum to one.
        """
        calibration = calibration_from(full_sweep())

        still = estimate(image_spec("480"), calibration)
        talkative_still = estimate(image_spec("480", text_tokens=2048), calibration)
        clip = estimate(video_spec(297), calibration)

        assert still.spec.text_tokens > still.spec.gen_tokens
        assert still.und_fraction > 0.2
        assert talkative_still.und_fraction > 0.5
        assert clip.und_fraction < 0.05
        assert still.und_fraction > 10 * clip.und_fraction
