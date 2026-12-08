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

"""Shared helpers for compact deterministic training task schedules."""

from collections.abc import Sequence


def _round_nonnegative_fraction(numerator: int, denominator: int) -> int:
    """Round one non-negative rational number to the nearest integer, ties up."""
    return (2 * numerator + denominator) // (2 * denominator)


def _build_linear_boolean_curriculum(
    *,
    total_steps: int,
    ramp_start_step: int,
    ramp_end_step: int,
    start_true_numerator: int,
    end_true_numerator: int,
    probability_denominator: int,
) -> list[bool]:
    """Build a deterministic low-discrepancy Boolean schedule with a linear ramp."""
    integer_fields = {
        "total_steps": total_steps,
        "ramp_start_step": ramp_start_step,
        "ramp_end_step": ramp_end_step,
        "start_true_numerator": start_true_numerator,
        "end_true_numerator": end_true_numerator,
        "probability_denominator": probability_denominator,
    }
    for field_name, value in integer_fields.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field_name} must be an integer, got {value!r}.")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    if not 0 <= ramp_start_step < ramp_end_step <= total_steps:
        raise ValueError(
            "Curriculum boundaries must satisfy 0 <= ramp_start_step < ramp_end_step <= total_steps, "
            f"got start={ramp_start_step}, end={ramp_end_step}, total={total_steps}."
        )
    ramp_steps = ramp_end_step - ramp_start_step
    if ramp_steps < 2:
        raise ValueError(f"A linear curriculum requires at least two ramp steps, got {ramp_steps}.")
    if probability_denominator <= 0:
        raise ValueError(f"probability_denominator must be positive, got {probability_denominator}.")
    if not 0 <= start_true_numerator <= probability_denominator:
        raise ValueError(
            "start_true_numerator must lie in [0, probability_denominator], "
            f"got {start_true_numerator}/{probability_denominator}."
        )
    if not 0 <= end_true_numerator <= probability_denominator:
        raise ValueError(
            "end_true_numerator must lie in [0, probability_denominator], "
            f"got {end_true_numerator}/{probability_denominator}."
        )

    def cumulative_true_target(consumed_steps: int) -> int:
        """Return the rounded target count after ``consumed_steps`` schedule entries."""
        if consumed_steps <= ramp_start_step:
            return _round_nonnegative_fraction(
                consumed_steps * start_true_numerator,
                probability_denominator,
            )
        if consumed_steps <= ramp_end_step:
            consumed_ramp_steps = consumed_steps - ramp_start_step
            # The ramp contains both endpoints. Summing its arithmetic sequence
            # with integers keeps the schedule identical across ranks and Python
            # processes without floating-point accumulation drift.
            numerator = 2 * (ramp_steps - 1) * (ramp_start_step + consumed_ramp_steps) * start_true_numerator + (
                end_true_numerator - start_true_numerator
            ) * consumed_ramp_steps * (consumed_ramp_steps - 1)
            denominator = 2 * (ramp_steps - 1) * probability_denominator
            return _round_nonnegative_fraction(numerator, denominator)

        numerator = (
            2 * ramp_start_step * start_true_numerator
            + ramp_steps * (start_true_numerator + end_true_numerator)
            + 2 * (consumed_steps - ramp_end_step) * end_true_numerator
        )
        denominator = 2 * probability_denominator
        return _round_nonnegative_fraction(numerator, denominator)

    schedule: list[bool] = []
    previous_target = 0
    for consumed_steps in range(1, total_steps + 1):
        target = cumulative_true_target(consumed_steps)
        increment = target - previous_target
        if increment not in (0, 1):
            raise RuntimeError(
                "A Boolean curriculum cumulative target must advance by zero or one, "
                f"got {increment} at step {consumed_steps}."
            )
        schedule.append(increment == 1)
        previous_target = target
    return schedule


def build_vqa_caption_curriculum_task_pairs(
    *,
    total_optimizer_steps: int,
    ramp_start_optimizer_step: int,
    ramp_end_optimizer_step: int,
    start_vqa_numerator: int,
    end_vqa_numerator: int,
    semantic_denominator: int,
    vqa_task_type: str,
    caption_task_type: str,
    image_reconstruction_task_type: str,
    video_reconstruction_task_type: str,
) -> list[tuple[str, str]]:
    """Build exact semantic-curriculum pairs while holding reconstruction at 50/50.

    Fractions describe VQA's share of the semantic microbatches. Every optimizer
    step contains one semantic microbatch and one reconstruction microbatch. The
    even steps retain the original VQA-plus-image pair. The odd steps start as
    caption-plus-video and are deterministically converted to VQA-plus-video to
    reach the requested curriculum, preserving the reconstruction mixture and
    the original latency-balanced pairing wherever possible.
    """
    integer_fields = {
        "total_optimizer_steps": total_optimizer_steps,
        "ramp_start_optimizer_step": ramp_start_optimizer_step,
        "ramp_end_optimizer_step": ramp_end_optimizer_step,
        "start_vqa_numerator": start_vqa_numerator,
        "end_vqa_numerator": end_vqa_numerator,
        "semantic_denominator": semantic_denominator,
    }
    for field_name, value in integer_fields.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field_name} must be an integer, got {value!r}.")
    if total_optimizer_steps <= 0 or total_optimizer_steps % 2 != 0:
        raise ValueError(f"total_optimizer_steps must be a positive even integer, got {total_optimizer_steps}.")
    if (
        ramp_start_optimizer_step % 2 != 0
        or ramp_end_optimizer_step % 2 != 0
        or not 0 <= ramp_start_optimizer_step < ramp_end_optimizer_step <= total_optimizer_steps
    ):
        raise ValueError(
            "Curriculum boundaries must be even optimizer steps satisfying "
            "0 <= start < end <= total, "
            f"got start={ramp_start_optimizer_step}, end={ramp_end_optimizer_step}, "
            f"total={total_optimizer_steps}."
        )
    if semantic_denominator <= 0:
        raise ValueError(f"semantic_denominator must be positive, got {semantic_denominator}.")
    minimum_vqa_numerator = (semantic_denominator + 1) // 2
    for field_name, numerator in (
        ("start_vqa_numerator", start_vqa_numerator),
        ("end_vqa_numerator", end_vqa_numerator),
    ):
        if not minimum_vqa_numerator <= numerator <= semantic_denominator:
            raise ValueError(
                f"{field_name} must describe a VQA semantic share in [1/2, 1], got {numerator}/{semantic_denominator}."
            )
    declared_task_types = (
        vqa_task_type,
        caption_task_type,
        image_reconstruction_task_type,
        video_reconstruction_task_type,
    )
    if any(not isinstance(task_type, str) or not task_type for task_type in declared_task_types):
        raise ValueError("Curriculum task types must be four distinct non-empty strings.")
    if len(set(declared_task_types)) != 4:
        raise ValueError("Curriculum task types must be four distinct non-empty strings.")

    # Half the optimizer steps are fixed VQA-plus-image pairs. On the video
    # slots, converting a fraction c from caption to VQA produces an overall
    # semantic VQA share of (1 + c) / 2.
    start_conversion_numerator = 2 * start_vqa_numerator - semantic_denominator
    end_conversion_numerator = 2 * end_vqa_numerator - semantic_denominator
    convert_video_slot_to_vqa = _build_linear_boolean_curriculum(
        total_steps=total_optimizer_steps // 2,
        ramp_start_step=ramp_start_optimizer_step // 2,
        ramp_end_step=ramp_end_optimizer_step // 2,
        start_true_numerator=start_conversion_numerator,
        end_true_numerator=end_conversion_numerator,
        probability_denominator=semantic_denominator,
    )

    task_pairs: list[tuple[str, str]] = []
    video_slot_index = 0
    for optimizer_step in range(total_optimizer_steps):
        if optimizer_step % 2 == 0:
            task_pairs.append((vqa_task_type, image_reconstruction_task_type))
            continue
        semantic_task_type = vqa_task_type if convert_video_slot_to_vqa[video_slot_index] else caption_task_type
        task_pairs.append((semantic_task_type, video_reconstruction_task_type))
        video_slot_index += 1
    return task_pairs


def build_balanced_task_sequence(task_counts: dict[str, int]) -> list[str]:
    """Interleave task names from a per-cycle count table."""
    if not task_counts:
        raise ValueError("task_counts must not be empty.")

    for task_name, count in task_counts.items():
        if count <= 0:
            raise ValueError(f"Task {task_name!r} must have a positive count, got {count}.")

    max_count = max(task_counts.values())
    task_sequence: list[str] = []
    for cycle_idx in range(max_count):
        for task_name, count in task_counts.items():
            if cycle_idx < count:
                task_sequence.append(task_name)
    return task_sequence


def build_anchored_task_pairs(
    *,
    anchor_task_type: str,
    partner_task_counts: dict[str, int],
) -> list[tuple[str, str]]:
    """Pair one fixed anchor task with a balanced partner-task sequence."""
    partner_task_sequence = build_balanced_task_sequence(partner_task_counts)
    return [(anchor_task_type, partner_task_type) for partner_task_type in partner_task_sequence]


def flatten_task_pairs(task_pairs: Sequence[tuple[str, str]]) -> list[str]:
    """Flatten grad-accum task pairs into the PatternDataloader task pattern."""
    return [task_type for task_pair in task_pairs for task_type in task_pair]
