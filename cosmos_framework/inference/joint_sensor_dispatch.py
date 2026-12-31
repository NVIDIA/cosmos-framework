# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The inferencer's arm for a bidirectional joint camera + range-sensor sample (retirement map item 3a, row 14).

Legacy ``inference.py:3999-4024`` dispatches a joint sensor sample -- one sample per batch, tri-sensor first, then
camera+LiDAR, then camera+radar -- before every other bidirectional step; each arm (:4987 / :5219 / :5320) writes the
sample args, runs its sampler on EVERY rank (the camera media load and the joint decode are replica collectives) and saves
on the output rank. The route's inferencer already wrote ``sample_args.json`` and resolved the seed; this module runs the
sampler and, on the writing rank, the saver (``postprocessing/joint_sensor_outputs``) and returns the receipt the
inferencer writes as ``sample_outputs.json``.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from typing import Any

import torch

from cosmos_framework.inference.pipelines import joint_sensor_transfer
from cosmos_framework.inference.postprocessing import joint_sensor_outputs
from cosmos_framework.inference.preprocessing.joint_sensor_requests import joint_mode_name
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.inference.preprocessing.requests import SampleOutputs

JOINT_SENSOR_BATCH_REFUSAL = "Batching is not supported for joint {mode} inference"
JOINT_SENSOR_MIX_REFUSAL = "Cannot mix joint {mode} and other samples in a batch"

_LEGACY_MODE_LABELS = {
    "camera+LiDAR": "cam+lidar",
    "camera+radar": "cam+radar",
    "camera+LiDAR+radar": "cam+lidar+radar",
}


def joint_sensor_job(batch: list[OmniSampleArgs]) -> OmniSampleArgs | None:
    """The joint sensor sample of a batch, with legacy's two assertions (``inference.py:4000-4001`` and the twins): every
    sample of the batch is joint, and the batch holds exactly one."""
    flags = [joint_mode_name(sample) for sample in batch]
    if not any(flags):
        return None
    mode = _LEGACY_MODE_LABELS[next(flag for flag in flags if flag is not None)]
    if not all(flags):
        raise ValueError(JOINT_SENSOR_MIX_REFUSAL.format(mode=mode))
    if len(batch) != 1:
        raise ValueError(JOINT_SENSOR_BATCH_REFUSAL.format(mode=mode))
    return batch[0]


def run_joint_sensor_sample(
    sample: OmniSampleArgs,
    *,
    executor: Any,
    seed: int,
    saving: bool,
    per_view_captions: bool,
    timer: Callable[[str], Any] | None = None,
    text_guardrail: Callable[[str, str], None] | None = None,
    sync_errors: Callable[..., Any] | None = None,
    video_guardrail: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    device: Any = "cuda",
) -> SampleOutputs | None:
    """Run legacy's joint arm for one sample: the sampler on this rank (collectives inside), the saver when this rank
    writes. Returns the receipt on the writing rank, ``None`` elsewhere."""
    scope = timer("OmniMoTModel.generate_samples_from_batch") if timer is not None else contextlib.nullcontext()
    pipeline = getattr(executor, "pipeline", executor)
    check_prompt: Callable[[str | list[str]], None] | None = None
    sync_replica: Callable[[], Any] = contextlib.nullcontext
    causal_radar = (
        getattr(getattr(pipeline, "config", None), "video_temporal_causal", False) and sample.radar is not None
    )
    if causal_radar:
        dims = getattr(pipeline, "parallel_dims", None)
        cp_mesh = getattr(dims, "cp_mesh", None)
        if text_guardrail is not None and getattr(dims, "dp_shard", 1) > getattr(dims, "cp_size", 1):
            raise ValueError("Causal radar text guardrails require FSDP shards within each replica.")
        if cp_mesh is not None and sync_errors is not None:
            # Causal radar has one CFG rank. Other replicas can run different requests.
            group = cp_mesh.get_group()
            sync_replica = functools.partial(sync_errors, group=group)
        if text_guardrail is not None:
            guard = text_guardrail

            def guard_prompt(prompt: str | list[str]) -> None:
                with sync_replica():
                    for caption in [prompt] if isinstance(prompt, str) else prompt:
                        guard(str(sample.output_dir), caption)

            check_prompt = guard_prompt

    with torch.no_grad(), scope:
        joint_output = joint_sensor_transfer.generate_joint_sensor_sample(
            sample,
            executor,
            per_view_captions=per_view_captions,
            seed=seed,
            device=device,
            **({"check_prompt": check_prompt, "sync_preparation": sync_replica} if causal_radar else {}),
        )
    if not saving:
        return None
    return joint_sensor_outputs.save_joint_sensor_outputs(
        sample, joint_output, pipeline=pipeline, run_video_guardrail=video_guardrail
    )
