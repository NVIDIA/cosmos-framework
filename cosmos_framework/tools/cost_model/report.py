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

"""Print the fitted token cost model and the per-sample cost table it implies.

CPU only -- no GPUs, no distributed init, just the container for the FLOP
estimator. Point it at a calibration written by
:mod:`cosmos_framework.tools.cost_model.benchmark`::

    python -m cosmos_framework.tools.cost_model.report --calibration calibration.json

Cost is reported as GPU-time, never as currency: a $/GPU-hour rate is
deployment-specific and multiplying it in here would only obscure the measurement.

Every shape is priced from the same fitted surface, so any shape can be quoted --
including ones no benchmark ran::

    python -m cosmos_framework.tools.cost_model.report \\
        --calibration calibration.json \\
        --bucket video:720:81 --bucket video:480:161 --bucket image:1024

Cost is a function of two token counts, not one: the understanding (text) tokens
``x`` and the generation (vision) tokens ``y``, which are charged separately
because their attention is asymmetric and because understanding tokens run
forward-only through a frozen tower. The ``und`` and ``gen`` columns show both.

The output leads with the fit itself (coefficients, r-squared, worst residual,
measured ranges, and the crossover where attention overtakes linear work) because
the table is only as trustworthy as those numbers -- and because a sweep that held
caption length fixed cannot identify the understanding coefficients at all, which
the fit block says outright rather than papering over. The ``resid`` column then
shows, per shape, how far the fit lands from that shape's own measurement, and the
resolution-collapse block checks the model's central assumption: that cost depends
on token counts and not on which resolution tier produced the tokens.

Prices are incremental: what adding one more sample to a step costs, which is
independent of how many tokens that step already holds. There are two fixed costs
and the distinction matters here -- ``F`` is paid per sample and so IS charged
incrementally, while ``c0`` is paid per step and is not. ``c0`` is printed with
the fit and charged in full in the ``newstep`` column, which is what the sample
costs when it does not fit and has to open a step of its own; those two columns
bracket the truth, and nothing here divides ``c0`` over an assumed step size to
quote a single number in between.

``--calibration`` takes several files and pools their measurements into one fit,
which is how the caption axis gets covered affordably: a clip-length curve wants
every resolution tier, but identifying the understanding coefficients needs a few
caption lengths at only a handful of shapes, and crossing the two wholesale buys
GPU hours' worth of rows that add nothing::

    python -m cosmos_framework.tools.cost_model.report \\
        --calibration frames_curve.json captions_curve.json

Without ``--calibration`` it reports the analytic layer alone (tokens and
FLOPs), which needs no measurement and no hardware.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from cosmos_framework.data.generator.cost_model.estimator import (
    SECONDS_PER_HOUR,
    Calibration,
    CostEstimate,
    FlopFlags,
    TokenCostModel,
    descriptor_from_json_file,
    estimate,
    fit_token_cost_model,
    flops_per_sample,
)
from cosmos_framework.data.generator.cost_model.spec import SampleSpec

TFLOP = 1e12


def parse_bucket(text: str) -> tuple[str, str, str, int]:
    """Parse ``modality:resolution[:frames[:aspect]]``.

    Examples: ``video:720:81``, ``video:480:161:16,9``, ``image:1024``. Frames
    default to 1, aspect to ``16,9``. Colon-separated because aspect keys
    already contain a comma.
    """
    parts = text.split(":")
    if len(parts) < 2:
        raise argparse.ArgumentTypeError(f"Expected modality:resolution[:frames[:aspect]], got {text!r}")
    modality, resolution = parts[0], parts[1]
    if modality not in ("image", "video"):
        raise argparse.ArgumentTypeError(f"Modality must be 'image' or 'video', got {modality!r}")
    try:
        frames = int(parts[2]) if len(parts) > 2 else 1
    except ValueError:
        raise argparse.ArgumentTypeError(f"Frame count must be an integer, got {parts[2]!r}") from None
    return modality, resolution, (parts[3] if len(parts) > 3 else "16,9"), frames


def build_specs(args: argparse.Namespace, calibration: Calibration | None) -> list[SampleSpec]:
    """Resolve the buckets to price: those requested, else those measured."""
    if args.bucket:
        return [
            SampleSpec(
                modality=modality,  # type: ignore[arg-type]
                resolution=resolution,
                aspect_ratio=aspect,
                num_pixel_frames=frames,
                text_tokens=args.text_tokens,
            )
            for modality, resolution, aspect, frames in args.bucket
        ]
    if calibration is None:
        raise SystemExit("Nothing to price: pass --bucket, or --calibration to reuse its measured buckets.")

    # Dedupe: a step-size sweep records the same shape under several keys. Keyed on
    # the caption length as well as the shape, because those are two different
    # prices -- collapsing them would silently drop every row of a caption sweep
    # but one, which is the axis most likely to be pooled in from a second file.
    unique: dict[tuple[str, int], SampleSpec] = {}
    for measurement in calibration.measurements.values():
        unique.setdefault((measurement.spec.name, measurement.spec.text_tokens), measurement.spec)
    return list(unique.values())


def format_table(estimates: list[CostEstimate]) -> str:
    """Render the estimates as a fixed-width table, resolution first and ascending frames within it.

    Every time-denominated column here is wall-clock LATENCY, not GPU-seconds:
    ``incr``/``newstep`` are ``CostEstimate.latency_sec_per_sample`` /
    ``.new_step_latency_sec_per_sample`` (the resource-cost GPU-second figures are
    still in ``CostEstimate`` and in ``--json`` output, just not printed here -- two
    numbers per cell was the thing making this table hard to read), and ``h/1k``
    is latency turned into hours per 1000 samples the same way. At ``cp_size == 1``
    these are numerically identical to the old GPU-second columns, so nothing
    changes there; at ``cp_size > 1`` they are the true per-sample wall-clock cost.

    ``TFLOP``/``MFU`` are deliberately NOT latency-denominated: MFU is a per-GPU
    throughput fraction (FLOPs achieved per GPU-second), and dividing its
    denominator by ``cp_size`` would make it look like one GPU alone achieved what
    ``cp_size`` GPUs achieved together, overstating it by exactly ``cp_size``. Per-GPU
    throughput is inherently a resource question, not a latency one.

    ``und`` and ``gen`` are the sample's two token counts, which are what it is
    priced from. ``quad`` is the share of marginal cost coming from the three
    attention terms and ``und%`` the share the understanding stream is
    responsible for, including the whole cross area, which exists only because
    generation attends over the text. The two need not sum to anything in
    particular, and neither reaches 100% while a per-sample ``F`` is charged,
    since that belongs to no stream. Both are RATIOS of latency (or equivalently
    GPU-seconds -- cp_size cancels), so they read the same either way. ``resid`` is
    how far the fit lands from that shape's own measurement (blank for a shape
    that was never run, ``extrap`` for one outside the fitted range); also a
    ratio, also cp_size-invariant. All of these are here so a number can be
    judged without cross-referencing the fit diagnostics.

    Rows are ordered by resolution tier, then ascending frame count within it, then
    ascending caption length within that (falling back to the bucket name for any
    remaining tie), rather than by cost, so both the clip-length curve at each
    resolution and the caption sweep at each shape read top to bottom.
    """
    cp_size = estimates[0].cp_size if estimates else 1
    header = (
        f"{'bucket':<22} {'und':>6} {'gen':>8} {'TFLOP':>8} {'incr':>10} {'newstep':>10} "
        f"{'h/1k':>9} {'MFU':>6} {'quad':>6} {'und%':>6} {'resid':>8}"
    )
    lines = [header]
    if cp_size > 1:
        lines.append(f"(incr/newstep/h-1k: wall-clock latency at cp={cp_size}; TFLOP/MFU stay per-GPU resource)")
    lines.append("-" * len(header))

    # One shape can appear at several caption lengths, and those are different
    # prices sharing a bucket name, so the label has to say which is which.
    captions_vary = len({item.spec.text_tokens for item in estimates}) > 1

    def sort_key(item: CostEstimate) -> tuple[int, int, int, str]:
        try:
            resolution = int(item.spec.resolution)
        except ValueError:
            resolution = 0
        return (resolution, item.spec.num_pixel_frames, item.spec.text_tokens, item.name)

    for item in sorted(estimates, key=sort_key):
        residual = item.residual_fraction
        if item.extrapolated_tokens:
            residual_text = "extrap"
        elif residual is None:
            residual_text = ""
        else:
            residual_text = f"{residual:+.1%}"
        label = f"{item.name}@txt{item.spec.text_tokens}" if captions_vary else item.name
        hours_per_1k = item.latency_sec_per_sample / SECONDS_PER_HOUR * 1_000.0
        lines.append(
            f"{label:<22} {item.spec.text_tokens:>6} {item.spec.gen_tokens:>8} "
            f"{item.flops_per_sample / TFLOP:>8.1f} "
            f"{item.latency_sec_per_sample:>10.4f} {item.new_step_latency_sec_per_sample:>10.4f} "
            f"{hours_per_1k:>9.2f} {item.mfu:>6.1%} "
            f"{item.quadratic_fraction:>6.0%} {item.und_fraction:>6.0%} {residual_text:>8}"
        )
    return "\n".join(lines)


def format_fit(model: TokenCostModel) -> str:
    """Render the fitted coefficients and the diagnostics needed to trust them.

    ``x`` is a sample's understanding (text) tokens and ``y`` its generation
    (vision + sound) tokens. Coefficients the data could not identify are printed
    as ``not identifiable`` rather than as zero, since zero would read as a
    measured absence of cost rather than an absence of evidence.

    Every coefficient here is wall-clock LATENCY, not the raw fitted GPU-seconds
    (still on ``TokenCostModel`` itself and in ``--json`` output, just not printed
    here as a second number per line). Two DIFFERENT divisors apply, because ``c0``
    and the rest are paid by different sets of ranks: ``c0`` is divided by
    ``world_size`` (every rank in the job pays it once per step, simultaneously),
    while ``F, A, B, C, D, E`` are divided by ``cp_size`` (only the ``cp_size``
    ranks in one group pay a per-sample term, since that group jointly produces
    one sample). At ``world_size == cp_size == 1`` every line here equals the raw
    fitted value, so nothing changes for a non-distributed or non-CP calibration.
    """

    tied = "DE_shared_linear" in model.fitted_terms

    def coefficient(term: str, value: float, unit: str, scale: float, divisor: int) -> str:
        if tied and term in ("D_und_token", "E_gen_token"):
            return f"{(value / divisor) * scale:.6f} {unit}  (tied: one rate for both streams)"
        if term not in model.fitted_terms:
            # Deliberately vague about the cause: the fit line below says whether
            # the sweep could not separate it or the solve turned it negative, and
            # those want different fixes.
            return "not fitted -- see the fit line below"
        return f"{(value / divisor) * scale:.6f} {unit}"

    cp = model.cp_size
    c0_coefficient = coefficient("c0_per_step", model.fixed_gpu_sec_per_step, "s/step", 1.0, model.world_size)
    c0_line = f"  c0 (per step)    {c0_coefficient}"
    if "c0_per_step" in model.fitted_terms:
        c0_line += " -- paste as fixed_gpu_sec_per_step" + (
            f" (per rank, over {model.world_size} ranks)" if model.world_size > 1 else ""
        )

    lines = [
        "token cost model   step_latency_sec = c0/world_size + sum[ A*x^2 + B*y^2 + C*x*y + D*x + E*y + F ] / cp_size",
        c0_line,
        f"  F (per sample)   {coefficient('F_per_sample', model.fixed_gpu_sec_per_sample, 'ms/sample', 1e3, cp)}",
        f"  A (und attn)     {coefficient('A_und_area', model.gpu_sec_per_und_area, 'ns/und token^2', 1e9, cp)}",
        f"  B (gen attn)     {coefficient('B_gen_area', model.gpu_sec_per_gen_area, 'ns/gen token^2', 1e9, cp)}",
        f"  C (cross attn)   {coefficient('C_cross_area', model.gpu_sec_per_cross_area, 'ns/und*gen', 1e9, cp)}",
        f"  D (und linear)   {coefficient('D_und_token', model.gpu_sec_per_und_token, 'us/und token', 1e6, cp)}",
        f"  E (gen linear)   {coefficient('E_gen_token', model.gpu_sec_per_gen_token, 'us/gen token', 1e6, cp)}",
        f"  fit              {model.num_points} steps, {model.distinct_und_tokens} distinct und length(s), "
        f"{model.distinct_gen_tokens} distinct gen length(s)",
        f"                   {model.source}",
        f"  quality          r^2={model.r_squared:.4f}, worst point off by {model.max_residual_fraction:.1%}",
        f"  measured range   und {model.und_token_range[0]:,} to {model.und_token_range[1]:,}, "
        f"gen {model.gen_token_range[0]:,} to {model.gen_token_range[1]:,} tokens",
    ]
    if model.crossover_gen_tokens > 0:
        lines.append(
            f"  crossover        {model.crossover_gen_tokens:,.0f} gen tokens "
            "(generation attention costs as much as linear generation work)"
        )
    lines.extend(_fit_caveats(model))
    return "\n".join(lines)


def _fit_caveats(model: TokenCostModel) -> list[str]:
    """Spell out what a sweep that under-varied caption length costs the caller.

    Two situations, with different consequences, so they get different notes.

    With the caption fixed and the batch fixed, ``D`` cannot be told apart from
    ``E`` and was tied to it, which overcharges understanding tokens, since
    ``D <= E`` physically. The same sweep also loses ``F`` -- a cost incremental
    pricing would have charged -- which undercharges. So the quote is not a bound
    in either direction, and the error concentrates on the understanding share of a
    sample: negligible on a long clip, most of the quote on a still.

    With ``D`` measured but no ``A``, the understanding cost is charged linearly in
    ``x``. If the caption never varied that is exact at the one length seen, since
    the terms combine as ``D' = D + A*x``. If it did vary, ``D`` is a real rate and
    the missing curvature understates long captions.

    A missing constant is a third kind of note, and reads differently from a missing
    curvature: ``c0`` and ``F`` at zero are not mismodelled shapes but absent floors,
    and what they change is what a whole step costs rather than what a token does.
    """
    low, high = model.und_token_range
    measured = f"{low:,}" if low == high else f"{low:,} to {high:,}"
    notes: list[str] = []
    if not model.und_identifiable:
        notes += [
            f"  NOTE             the caption was {measured} tokens in every measured step and the batch",
            "                   size never varied, so D could not be separated from E and was TIED to",
            "                   it. That overcharges understanding tokens (D <= E physically, since they",
            "                   are forward-only through a frozen tower), while the same sweep loses F,",
            "                   which undercharges. The two errors have opposite signs, so prices below",
            "                   are NOT bounds in either direction. Both land on the understanding share",
            "                   (the und% column) -- negligible on a long clip, most of the quote on a",
            "                   still. Sweep three or more --text-tokens values, and include shapes short",
            "                   enough that --tokens-per-step has to batch them up.",
        ]
    elif "A_und_area" not in model.fitted_terms:
        if model.distinct_und_tokens < 2:
            notes += [
                f"  NOTE             the caption was {measured} tokens throughout, so the two understanding",
                "                   terms collapsed into one per-sample rate. Prices are right at that",
                "                   caption length; another one is extrapolated linearly through what is",
                "                   really a quadratic. Sweep three or more --text-tokens values to split them.",
            ]
        else:
            notes += [
                "  NOTE             no understanding-attention term survived, so the understanding stream is",
                f"                   charged linearly in x over the {measured} tokens measured. Captions beyond",
                "                   that are understated, since the x^2 term only bites at the long end.",
            ]
    if "C_cross_area" not in model.fitted_terms:
        notes += [
            "  NOTE             no cross term survived, so generation attending over the text is not",
            "                   charged as such. The mask says that attention happens, so its cost has",
            "                   been absorbed into B and E at the caption lengths measured. Harmless while",
            "                   x stays small next to y; it understates a long caption on a short clip.",
        ]
    if "c0_per_step" not in model.fitted_terms:
        notes += [
            "  NOTE             no per-step floor survived, so c0 is zero. A sample that has to open a",
            "                   step of its own is then quoted the same as one joining a step already",
            "                   underway (the incr and newstep columns agree), and a time budget built",
            "                   from this fit reserves nothing per iteration. Expected when the benchmark",
            "                   ran without --optimizer, the update being most of what c0 is; re-run with",
            "                   it to measure a floor worth reserving.",
        ]
    if "F_per_sample" not in model.fitted_terms:
        notes += [
            "  NOTE             no per-sample fixed cost survived, so F is not charged and per-sample",
            "                   setup sits in c0 and the linear rates instead. Incremental prices are",
            "                   understated by however much of a sample's floor is really per-sample.",
            "                   The batch size comes from --tokens-per-step, so it only varies where",
            "                   the shapes do: if every shape measured was longer than the target, every",
            "                   step ran one sample, c0 + n*F is a single number and nothing can divide",
            "                   it. Add a shorter shape, or raise the target.",
        ]
    return notes


def format_collapse(estimates: list[CostEstimate]) -> str:
    """Check whether the resolutions really fall on one cost-versus-tokens curve.

    A token is a fixed 4096 pixels at every resolution, so cost per token should
    not depend on which tier produced it. Printing per-tier mean residuals turns
    that from an assumption into something visible: a tier that sits
    consistently off zero means resolution matters beyond token count, most
    likely through latent-grid padding or per-tier VAE encode chunking.
    """
    by_resolution: dict[str, list[float]] = {}
    for item in estimates:
        residual = item.residual_fraction
        if residual is not None and not item.extrapolated_tokens:
            by_resolution.setdefault(item.spec.resolution, []).append(residual)
    if not by_resolution:
        return ""
    lines = ["resolution collapse (mean signed residual of the shared fit, per tier)"]
    for resolution in sorted(by_resolution, key=lambda tier: (len(tier), tier)):
        residuals = by_resolution[resolution]
        mean = sum(residuals) / len(residuals)
        worst = max(residuals, key=abs)
        lines.append(f"  {resolution + 'p':<8} n={len(residuals):<3} mean {mean:+.1%}  worst {worst:+.1%}")
    return "\n".join(lines)


def format_analytic_table(specs: list[SampleSpec], flops: list[float]) -> str:
    """Render tokens and FLOPs only, for when there is no calibration."""
    header = f"{'bucket':<22} {'gen tokens':>11} {'text tokens':>12} {'tokens':>8} {'TFLOP':>9}"
    lines = [header, "-" * len(header)]
    for spec, sample_flops in zip(specs, flops, strict=True):
        lines.append(
            f"{spec.name:<22} {spec.gen_tokens:>11} {spec.text_tokens:>12} "
            f"{spec.total_tokens:>8} {sample_flops / TFLOP:>9.1f}"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--calibration",
        nargs="+",
        help=(
            "Calibration JSON from the benchmark. Omit for analytic output only. Several files are pooled into "
            "one fit, so a small caption sweep can extend an existing clip-length curve without re-measuring it. "
            "Pooled runs must agree on the model, the device, the world size and whether the parameter update "
            "was timed, since none of those leave step time comparable."
        ),
    )
    parser.add_argument(
        "--model-config",
        help="HF model config JSON, for analytic output without a calibration.",
    )
    parser.add_argument(
        "--bucket",
        action="append",
        type=parse_bucket,
        default=[],
        help="Bucket to price as modality:resolution[:frames[:aspect]]. Repeatable.",
    )
    parser.add_argument("--text-tokens", type=int, default=512, help="Caption tokens per sample for --bucket specs.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration = Calibration.load_all(args.calibration) if args.calibration else None
    specs = build_specs(args, calibration)

    if calibration is None:
        if not args.model_config:
            raise SystemExit("Analytic output needs --model-config (an HF config JSON) to know the architecture.")
        descriptor = descriptor_from_json_file(args.model_config)
        flops = [flops_per_sample(descriptor, spec, FlopFlags()) for spec in specs]
        if args.json:
            print(
                json.dumps(
                    [
                        {"name": spec.name, "total_tokens": spec.total_tokens, "flops_per_sample": value}
                        for spec, value in zip(specs, flops, strict=True)
                    ],
                    indent=2,
                )
            )
        else:
            print(format_analytic_table(specs, flops))
        return

    cost_model = fit_token_cost_model(calibration)
    estimates = [estimate(spec, calibration, cost_model) for spec in specs]

    if args.json:
        fit_json = _fit_as_dict(cost_model)
        print(json.dumps({"fit": fit_json, "estimates": [_as_dict(item) for item in estimates]}, indent=2))
        return

    print(f"model      {calibration.model_name}")
    print(f"device     {calibration.device_name} x{calibration.world_size} (peak {calibration.peak_tflops_per_gpu} TF)")
    if len(args.calibration) > 1:
        print(f"pooled     {len(args.calibration)} calibrations, {len(calibration.measurements)} measured steps")
    # The EMA average is stated rather than read off the calibration: the benchmark
    # builds no net_ema, so no run has ever included it. The update is a flag, and the
    # two are the same kind of omission -- per-step work missing from c0.
    untimed = ["parameter update"] if not calibration.measured_optimizer_step else []
    untimed.append("EMA average")
    print(
        f"measured   no {' or '.join(untimed)}: c0 excludes {'them' if len(untimed) > 1 else 'it'} and is a lower bound"
    )
    # Compute precision scales every coefficient; the FSDP dtypes move only c0. Said
    # here because a fit carries no other trace of them and prices nothing else.
    print(
        f"dtypes     compute {calibration.precision}, FSDP master {calibration.fsdp_master_dtype}, "
        f"gradient reduce {calibration.fsdp_reduce_dtype}"
    )
    print("pricing    incremental (A*x^2 + B*y^2 + C*x*y + D*x + E*y + F; the step's c0 is not charged)")
    print()
    print(format_fit(cost_model))
    print()
    print(format_table(estimates))
    collapse = format_collapse(estimates)
    if collapse:
        print()
        print(collapse)


def _fit_as_dict(model: TokenCostModel) -> dict[str, object]:
    """The fitted coefficients, plus the one derived figure a config is written in.

    ``fixed_sec_per_step_per_rank`` is a property rather than a field, so it would
    not survive ``asdict``, and it is the only term whose config field is not the
    fitted value itself. Emitting it here is what keeps pinning a fit into an
    experiment free of arithmetic to get wrong.

    Six of the seven config fields are then a copy by name. The seventh is not: a
    config's ``fixed_gpu_sec_per_step`` takes the value emitted here, while the key
    of that name below is the same cost summed over ``world_size`` ranks. Anything
    scripting the paste has to cross over on that one key.
    """
    return {**asdict(model), "fixed_sec_per_step_per_rank": model.fixed_sec_per_step_per_rank}


def _as_dict(item: CostEstimate) -> dict[str, object]:
    return {
        "name": item.name,
        "total_tokens": item.total_tokens,
        "und_tokens": item.spec.text_tokens,
        "gen_tokens": item.spec.gen_tokens,
        "flops_per_sample": item.flops_per_sample,
        "marginal_gpu_sec_per_sample": item.marginal_gpu_sec_per_sample,
        "new_step_gpu_sec_per_sample": item.new_step_gpu_sec_per_sample,
        "cp_size": item.cp_size,
        "latency_sec_per_sample": item.latency_sec_per_sample,
        "new_step_latency_sec_per_sample": item.new_step_latency_sec_per_sample,
        "marginal_tflops_per_gpu": item.marginal_tflops_per_gpu,
        "mfu": item.mfu,
        "gpu_hours_per_1k_samples": item.gpu_hours_per_1k_samples,
        "quadratic_fraction": item.quadratic_fraction,
        "und_fraction": item.und_fraction,
        "measured_marginal_gpu_sec_per_sample": item.measured_marginal_gpu_sec_per_sample,
        "residual_fraction": item.residual_fraction,
        "extrapolated_tokens": item.extrapolated_tokens,
        "extrapolated_und_tokens": item.extrapolated_und_tokens,
        "source": item.source,
    }


if __name__ == "__main__":
    main()
