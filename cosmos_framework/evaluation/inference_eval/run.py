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

"""Evaluation entrypoint over the standalone inference route (legacy ``scripts/eval.py``; retirement row 9, map 4b).

Dataset-driven action evaluation (``dataset.model_mode`` joint / forward_dynamics / inverse_dynamics / wam): the dataset of a
training recipe is iterated as ``(sample, data_batch)`` pairs (``inference/preprocessing/dataset_requests``), each pair runs
through the Inferencer's prepared-batch entry (``generate_prepared_batch``, the original's direct batch entry) and is scored
against the batch's ground truth; ``vision`` scores pre-generated videos against a GT directory (CPU only).
"""

from cosmos_framework.runtime.launch.script_init import init_script, is_rank0

init_script(
    env={
        "COSMOS_TRAINING": "1",
    }
)

import json
from pathlib import Path
from typing import Any

import pydantic
import torch
import tyro

from cosmos_framework.checkpoint.registrations import register_checkpoints
from cosmos_framework.data.generator.processors.data_utils import read_positive_int_metadata
from cosmos_framework.datasets.generator.action.utils.action_processing import (
    get_action_processing_records,
)
from cosmos_framework.evaluation.inference_eval.metrics_glue import (
    aggregate_metrics,
    compute_sample_metrics,
    compute_video_metrics,
    derive_match_key_and_group,
    extract_gt_action,
    extract_gt_video,
)
from cosmos_framework.inference.preprocessing.dataset_requests import DatasetArgs, create_dataset
from cosmos_framework.inference.preprocessing.images import read_media_frames
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.preprocessing.requests import SampleOutputs, SetupOverrides, tyro_cli
from cosmos_framework.inference.runner import create_inferencer, init_cli_logging
from cosmos_framework.runtime.logging import log


class EvalArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    setup: tyro.conf.OmitArgPrefixes[SetupOverrides] = OmniSetupOverrides.model_construct()
    """Model and parallelism configuration."""
    dataset: DatasetArgs = DatasetArgs.model_construct()
    """Dataset loading configuration. ``dataset.model_mode`` selects the eval path:
    ``joint`` / ``forward_dynamics`` / ``inverse_dynamics`` / ``wam`` → action eval
    (dataset-driven inference + scoring); ``vision`` → score pre-generated videos vs GT
    (predictions must already exist; generate them with ``cosmos_framework.inference``)."""
    compute_metrics: bool = True
    """Compute per-sample metrics and write metrics.json sidecars + metrics_aggregate.json."""
    gt_dir: Path | None = None
    """Directory of ground-truth videos. Required for vision eval."""
    predictions_dir: Path | None = None
    """Root containing pre-generated prediction videos. Required for vision eval."""
    predictions_glob: str = "**/vision.mp4"
    """Glob (relative to ``predictions_dir``) for the predicted videos to score."""
    gt_extension: str = ".mp4"
    """File extension on the GT side (e.g. ``.mp4``, ``.mov``)."""


def eval_action(args: EvalArgs) -> list[SampleOutputs]:
    """Run action dataset inference: load dataset in memory, run inference, save outputs."""
    if args.setup.output_dir is None:
        raise ValueError("'output_dir' is required")
    if args.dataset.model_mode == "vision":
        raise ValueError("eval_action requires an action mode; got dataset.model_mode='vision'")

    setup = args.setup.build_setup()
    init_cli_logging(setup.output_dir)
    log.debug(f"{args.__class__.__name__}({args})")

    register_checkpoints()
    samples = create_dataset(
        args.dataset,
        config_args=setup,
    )
    log.info(f"Loaded {len(samples)} samples in memory")

    # The route's lifecycle owner over the setup (``runner.create_inferencer``); it loads the executor on the first batch.
    owner = create_inferencer(setup)
    settings = owner.settings

    output_dir = setup.output_dir
    all_outputs: list[SampleOutputs] = []
    for i, (sample_args, data_batch) in enumerate(samples):
        assert sample_args.name
        sample_args.output_dir = output_dir / sample_args.name
        sample_args = sample_args.build_sample(model_config=settings)
        log.info(f"[{i + 1}/{len(samples)}] Processing: {sample_args.name}")
        gt_video: torch.Tensor | None = None
        gt_action: tuple[torch.Tensor, torch.Tensor | None] | None = None
        raw_gt: dict[str, Any] | None = None
        if args.compute_metrics:
            # The GT pixels are snapshotted BEFORE generation (the model normalizes ``video`` in place, as the original notes);
            # the tokenizer alignment is applied after the batch, once the route has loaded the executor.
            video = data_batch.get("video")
            raw_gt = (
                None
                if sample_args.model_mode.value == "policy"
                else {
                    "video": None if video is None else video.detach().clone(),
                    "image_size": data_batch.get("image_size"),
                }
            )
            gt_action = extract_gt_action(data_batch)
        batch_outputs = owner.generate_prepared_batch([sample_args], data_batch)
        if raw_gt is not None:
            pipeline = getattr(owner.executor, "pipeline", owner.executor)
            gt_video = extract_gt_video(
                raw_gt,
                spatial_compression_factor=pipeline.tokenizer_vision_gen.spatial_compression_factor,
            )
        all_outputs.extend(batch_outputs)

        if args.compute_metrics and batch_outputs:
            sample_output = batch_outputs[0]
            if sample_output.status == "success":
                metrics = compute_sample_metrics(
                    sample_args.name,
                    gt_video,
                    gt_action,
                    sample_output,
                    sample_args.output_dir,
                    sample_args.vision_extension,
                    action_record=(get_action_processing_records(data_batch) or [None])[0],
                    num_views=(read_positive_int_metadata(data_batch, "sample_n_views", 1) or [None])[0],
                )
                (sample_args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
                log.info(f"Metrics for {sample_args.name}: {metrics}")

    if setup.benchmark and is_rank0():
        benchmark_file = output_dir / "benchmark.json"
        benchmark_file.write_text(json.dumps(owner.get_timer_results(), indent=2, sort_keys=True))
        log.success(f"Saved benchmark to '{benchmark_file}'")

    if args.compute_metrics and is_rank0():
        aggregate = aggregate_metrics(output_dir)
        aggregate_file = output_dir / "metrics_aggregate.json"
        aggregate_file.write_text(json.dumps(aggregate, indent=2, sort_keys=True))
        log.success(f"Saved aggregated metrics to '{aggregate_file}'")

    return all_outputs


def eval_vision(args: EvalArgs) -> None:
    """Score pre-generated videos against a ground-truth directory. CPU-only.

    Predictions must already exist on disk (generate them with
    ``cosmos_framework.inference``; see training.md). This function only pairs
    each prediction with a GT video and computes per-clip PSNR / SSIM.
    """
    if args.dataset.model_mode != "vision":
        raise ValueError(f"eval_vision requires dataset.model_mode='vision'; got {args.dataset.model_mode!r}")
    if args.setup.output_dir is None:
        raise ValueError("'setup.output_dir' is required")
    if args.gt_dir is None:
        raise ValueError("'gt_dir' is required for vision eval")
    if args.predictions_dir is None:
        raise ValueError("'predictions_dir' is required for vision eval")
    if not args.gt_dir.exists():
        raise FileNotFoundError(f"gt_dir does not exist: {args.gt_dir}")
    if not args.predictions_dir.exists():
        raise FileNotFoundError(f"predictions_dir does not exist: {args.predictions_dir}")

    output_dir = args.setup.output_dir
    init_cli_logging(output_dir)
    log.debug(f"{args.__class__.__name__}({args})")

    pred_paths = sorted(args.predictions_dir.glob(args.predictions_glob))
    log.info(f"Found {len(pred_paths)} prediction file(s) under {args.predictions_dir} / {args.predictions_glob!r}")
    if not pred_paths:
        raise ValueError(f"no prediction files matched {args.predictions_glob!r} under {args.predictions_dir}")
    scored = 0
    skipped_missing_gt = 0
    for i, pred_path in enumerate(pred_paths):
        match_key, group = derive_match_key_and_group(pred_path, args.predictions_dir)
        bucket = group or "default"
        gt_path = args.gt_dir / f"{match_key}{args.gt_extension}"
        if not gt_path.exists():
            relative_pred_path = pred_path.resolve().relative_to(args.predictions_dir.resolve())
            log.warning(
                f"[{i + 1}/{len(pred_paths)}] prediction path {relative_pred_path} has no matching GT; skipping"
            )
            skipped_missing_gt += 1
            continue

        # Load GT — read all frames; `compute_video_metrics` caps the pred read with +1.
        gt_video, _ = read_media_frames(gt_path, max_frames=10**9)

        try:
            video_metrics = compute_video_metrics(gt_video, pred_path, mode="vision")
        except ValueError as e:
            log.warning(f"[{i + 1}/{len(pred_paths)}] skip {pred_path} (shape mismatch): {e}")
            continue

        if pred_path.name.startswith("vision."):
            sample_dir = output_dir / pred_path.resolve().relative_to(args.predictions_dir.resolve()).parent
        else:
            sample_dir = output_dir / bucket / match_key
        sample_dir.mkdir(parents=True, exist_ok=True)
        metrics = {"mode": bucket, "name": match_key, **video_metrics}
        (sample_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
        log.info(f"[{i + 1}/{len(pred_paths)}] {bucket}/{match_key}: {video_metrics}")

        scored += 1

    log.info(f"scored {scored} / {len(pred_paths)} samples; skipped {skipped_missing_gt} for missing GT")

    if is_rank0():
        aggregate = aggregate_metrics(output_dir)
        aggregate_file = output_dir / "metrics_aggregate.json"
        aggregate_file.write_text(json.dumps(aggregate, indent=2, sort_keys=True))
        log.success(f"Saved aggregated metrics to '{aggregate_file}'")


def main() -> None:
    args = tyro_cli(EvalArgs, description=__doc__)
    if args.dataset.model_mode == "vision":
        eval_vision(args)
    else:
        eval_action(args)


if __name__ == "__main__":
    main()
