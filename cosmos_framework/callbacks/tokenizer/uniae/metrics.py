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

from cosmos_framework.callbacks.tokenizer.uniae.common import (
    HAS_WANDB,
    Any,
    Callback,
    dist,
    distributed,
    logging,
    math,
    time,
    torch,
    wandb,
)
from cosmos_framework.data.tokenizer.visual.task_types import (
    TaskFamily,
    get_task_family,
    normalize_task_type,
    task_type_is,
)
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import stack_with_bounded_inputs


class MetricsLoggingCallback(Callback):
    """Callback for logging training metrics to wandb and console.

    This callback accumulates metrics across gradient accumulation steps and,
    optionally, across optimizer steps. It reduces and logs exact windowed
    averages at each configured distributed reduction boundary.

    Args:
        log_interval: Interval (in iterations) for logging to console.
        log_to_wandb: Whether to log to W&B at reduction boundaries.
        distributed_reduce_interval: Number of optimizer steps accumulated
            before metrics are reduced and logged. The default preserves
            per-step behavior. Reduction boundaries use absolute training
            iterations, so the first window after a non-boundary resume can be
            shorter than this interval; averages and throughput use the actual
            number of accumulated optimizer steps.
    """

    def __init__(
        self,
        log_interval: int = 50,
        log_to_wandb: bool = True,
        distributed_reduce_interval: int = 1,
    ) -> None:
        super().__init__()
        if (
            isinstance(distributed_reduce_interval, bool)
            or not isinstance(distributed_reduce_interval, int)
            or distributed_reduce_interval <= 0
        ):
            raise ValueError(
                f"distributed_reduce_interval must be a positive integer, got {distributed_reduce_interval!r}."
            )
        self.log_interval = log_interval
        self.log_to_wandb = log_to_wandb
        self.distributed_reduce_interval = distributed_reduce_interval
        # Accumulators for gradient accumulation (per-metric tracking)
        self._accumulated_metrics: dict[str, torch.Tensor] = {}
        self._metric_counts: dict[str, int] = {}
        self._weighted_metric_sums: dict[str, torch.Tensor] = {}
        self._weighted_metric_weights: dict[str, torch.Tensor] = {}
        self._max_metrics: dict[str, torch.Tensor] = {}
        self._min_metrics: dict[str, torch.Tensor] = {}
        self._task_loss_sums: dict[str, torch.Tensor] = {}
        self._task_loss_counts: dict[str, int] = {}
        self._loss_sum: torch.Tensor | None = None
        self._loss_count: int = 0
        # Throughput tracking
        self._step_start_time: float | None = None
        self._dataloader_start_time: float | None = None
        self._dataloader_elapsed: float = 0.0
        self._batch_token_counts: dict[str, torch.Tensor] = {}
        self._batch_sample_counts: dict[str, torch.Tensor] = {}
        self._optimizer_steps_accumulated: int = 0

    @staticmethod
    def _to_scalar_tensor(value: Any, device: torch.device) -> torch.Tensor | None:
        """Convert scalar-like values to detached float tensors without host sync."""
        if isinstance(value, torch.Tensor):
            scalar = value.detach()
            if scalar.numel() != 1:
                scalar = scalar.mean()
            return scalar.to(dtype=torch.float32).clone()
        if isinstance(value, (int, float)):
            return torch.tensor(float(value), device=device, dtype=torch.float32)
        return None

    @staticmethod
    def _metric_prefix(metric_key: str) -> str:
        """Return the task-qualified prefix for a metric key."""
        return metric_key.rsplit("/", 1)[0] if "/" in metric_key else metric_key

    @staticmethod
    def _metric_name(metric_key: str) -> str:
        """Return the suffix portion of a metric key."""
        return metric_key.rsplit("/", 1)[-1]

    @staticmethod
    def _resolve_batched_reduce_keys(value_maps: list[dict[str, torch.Tensor]]) -> list[str]:
        """Resolve a shared distributed key order for one optimizer step."""
        local_keys = {key for values in value_maps for key in values}
        if not local_keys:
            return []

        if dist.is_available() and dist.is_initialized():
            gathered_keys: list[set[str] | None] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_keys, local_keys)
            return sorted({key for key_set in gathered_keys if key_set is not None for key in key_set})
        return sorted(local_keys)

    @staticmethod
    def _batched_reduce_tensor_map(
        values: dict[str, torch.Tensor],
        *,
        op: Any,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        keys: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Reduce a map of scalar tensors with a single collective."""
        if keys is None:
            keys = MetricsLoggingCallback._resolve_batched_reduce_keys([values])
        if not keys:
            return {}

        if op == dist.ReduceOp.SUM:
            fill_value = 0.0
        elif op == dist.ReduceOp.MAX:
            fill_value = float("-inf")
        elif op == dist.ReduceOp.MIN:
            fill_value = float("inf")
        else:
            raise ValueError(f"Unsupported reduce op for batched reduction: {op}")

        stacked = stack_with_bounded_inputs(
            [
                values.get(
                    key,
                    torch.tensor(fill_value, device=device, dtype=dtype),
                ).to(device=device, dtype=dtype)
                for key in keys
            ],
            dim=0,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stacked, op=op)
        return {key: stacked[idx] for idx, key in enumerate(keys)}

    def _resolve_rec_sample_count(
        self,
        metric_prefix: str,
        loss_dict: dict[str, Any],
        data_batch: dict[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Resolve the local sample count used by reconstruction metrics."""
        count_value = loss_dict.get(f"{metric_prefix}/collate_used_samples")
        scalar_count = self._to_scalar_tensor(count_value, device)
        if scalar_count is not None:
            return scalar_count

        batch_count = self._to_scalar_tensor(data_batch.get("collate_used_samples"), device)
        if batch_count is not None:
            return batch_count

        coords = data_batch.get("coords")
        if coords is not None and coords.numel() > 0:
            return coords[:, 0].amax().detach().to(dtype=torch.float32) + 1.0

        return torch.ones((), device=device, dtype=torch.float32)

    def _resolve_patch_count(
        self,
        data_batch: dict[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Resolve the local sparse-token count used by latent-space metrics."""
        coords = data_batch.get("coords")
        if coords is not None:
            return torch.tensor(float(coords.shape[0]), device=device, dtype=torch.float32)
        return torch.ones((), device=device, dtype=torch.float32)

    def _resolve_metric_weight(
        self,
        metric_key: str,
        task_type: str,
        loss_dict: dict[str, Any],
        data_batch: dict[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return a local weighting factor for metrics that need weighted aggregation."""
        metric_name = self._metric_name(metric_key)
        metric_prefix = self._metric_prefix(metric_key)

        if metric_name == "itg_loss":
            weighted_denominator = self._to_scalar_tensor(
                loss_dict.get(f"{metric_prefix}/itg_weighted_denominator"),
                device,
            )
            if weighted_denominator is not None:
                return weighted_denominator
            return self._to_scalar_tensor(loss_dict.get(f"{metric_prefix}/itg_num_valid_tokens"), device)

        if metric_name in {"itg_token_accuracy", "itg_token_loss"}:
            return self._to_scalar_tensor(loss_dict.get(f"{metric_prefix}/itg_num_valid_tokens"), device)

        if task_type_is(
            task_type, TaskFamily.IMAGE_RECONSTRUCTION, TaskFamily.VIDEO_RECONSTRUCTION
        ) and metric_name in {
            "rec_loss",
            "perceptual_loss",
            "clip_loss",
            "gram_loss",
            "video_perceptual_loss",
            "video_i3d_gram_loss",
            "video_i3d_feature_loss",
            "nll_loss",
            "nll_loss_d",
        }:
            return self._resolve_rec_sample_count(metric_prefix, loss_dict, data_batch, device)

        if task_type_is(
            task_type, TaskFamily.IMAGE_RECONSTRUCTION, TaskFamily.VIDEO_RECONSTRUCTION
        ) and metric_name in {"commit_loss", "kl_loss", "logvar"}:
            return self._resolve_patch_count(data_batch, device)

        if metric_name == "outlier_loss":
            return self._to_scalar_tensor(loss_dict.get(f"{metric_prefix}/outlier_group_count"), device)

        if metric_name == "latent_outlier_fraction":
            return self._to_scalar_tensor(loss_dict.get(f"{metric_prefix}/outlier_token_count"), device)

        return None

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Accumulate metrics after each micro-batch (before optimizer step).

        This is called for every forward/backward pass, including during
        gradient accumulation. We accumulate metrics here to average them
        across all micro-batches. Each metric is tracked separately since
        different tasks may have different metrics.

        Args:
            model: The model.
            data_batch: Input data batch.
            output_batch: Output from training_step.
            loss: Loss tensor.
            iteration: Current iteration.
        """
        # Fallback for non-standard trainer flows that may skip batch_start callback.
        if self._step_start_time is None:
            self._step_start_time = time.monotonic()

        fallback_device = loss.device if isinstance(loss, torch.Tensor) else torch.device("cpu")
        task_type = normalize_task_type(output_batch.get("task_type"), default="unknown")
        task_family = get_task_family(task_type)

        scalar_loss = self._to_scalar_tensor(loss, fallback_device)
        if scalar_loss is not None:
            if self._loss_sum is None:
                self._loss_sum = scalar_loss
            else:
                self._loss_sum += scalar_loss
            self._loss_count += 1
            if task_family in {TaskFamily.IMAGE_RECONSTRUCTION, TaskFamily.VIDEO_RECONSTRUCTION}:
                task_total_loss_key = f"train-{task_type}/total_loss"
                if task_total_loss_key not in self._task_loss_sums:
                    self._task_loss_sums[task_total_loss_key] = scalar_loss.clone()
                    self._task_loss_counts[task_total_loss_key] = 0
                else:
                    self._task_loss_sums[task_total_loss_key] += scalar_loss
                self._task_loss_counts[task_total_loss_key] += 1

        # Track throughput: count tokens and samples per task
        if task_family in {TaskFamily.IMAGE_CAPTION, TaskFamily.IMAGE_VQA}:
            loss_dict_raw = output_batch.get("loss_dict", {})
            token_bucket = "vqa_tokens" if task_family is TaskFamily.IMAGE_VQA else "caption_tokens"
            patch_bucket = "vqa_image_patches" if task_family is TaskFamily.IMAGE_VQA else "caption_image_patches"
            for k, v in loss_dict_raw.items():
                if k.endswith("/itg_num_valid_tokens"):
                    val = self._to_scalar_tensor(v, fallback_device)
                    if val is not None:
                        self._batch_token_counts[token_bucket] = self._batch_token_counts.get(
                            token_bucket,
                            torch.zeros((), device=val.device, dtype=torch.float64),
                        ) + val.to(dtype=torch.float64)
            for k, v in loss_dict_raw.items():
                if "num_patches" in k:
                    val = self._to_scalar_tensor(v, fallback_device)
                    if val is not None:
                        self._batch_token_counts[patch_bucket] = self._batch_token_counts.get(
                            patch_bucket,
                            torch.zeros((), device=val.device, dtype=torch.float64),
                        ) + val.to(dtype=torch.float64)
        elif task_family in {TaskFamily.IMAGE_RECONSTRUCTION, TaskFamily.VIDEO_RECONSTRUCTION}:
            sample_bucket = (
                "video_rec_samples" if task_family is TaskFamily.VIDEO_RECONSTRUCTION else "image_rec_samples"
            )
            local_samples = self._resolve_rec_sample_count(
                self._metric_prefix(f"train-{task_type}/total_loss"),
                output_batch.get("loss_dict", {}),
                data_batch,
                fallback_device,
            )
            if local_samples is not None:
                self._batch_sample_counts[sample_bucket] = self._batch_sample_counts.get(
                    sample_bucket,
                    torch.zeros((), device=local_samples.device, dtype=torch.float64),
                ) + local_samples.to(dtype=torch.float64)

        loss_dict = output_batch.get("loss_dict", {})

        # Accumulate metrics with per-metric counts
        for key, value in loss_dict.items():
            scalar_value = self._to_scalar_tensor(value, fallback_device)
            if scalar_value is None:
                continue
            if key not in self._accumulated_metrics:
                self._accumulated_metrics[key] = scalar_value.clone()
                self._metric_counts[key] = 0
            else:
                self._accumulated_metrics[key] += scalar_value
            self._metric_counts[key] += 1

            metric_weight = self._resolve_metric_weight(
                key,
                str(task_type),
                loss_dict,
                data_batch,
                fallback_device,
            )
            if metric_weight is not None:
                if key not in self._weighted_metric_sums:
                    self._weighted_metric_sums[key] = (scalar_value * metric_weight).clone()
                    self._weighted_metric_weights[key] = metric_weight.clone()
                else:
                    self._weighted_metric_sums[key] += scalar_value * metric_weight
                    self._weighted_metric_weights[key] += metric_weight

            if key.endswith(("/logvar_max", "/latent_outlier_margin_max")):
                current = self._max_metrics.get(key)
                self._max_metrics[key] = (
                    scalar_value.clone() if current is None else torch.maximum(current, scalar_value)
                )
            elif key.endswith("/logvar_min"):
                current = self._min_metrics.get(key)
                self._min_metrics[key] = (
                    scalar_value.clone() if current is None else torch.minimum(current, scalar_value)
                )

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Reduce and log metrics at the configured optimizer-step interval.

        This is called once per optimizer step after gradient accumulation. The
        callback retains detached local sufficient statistics between reduction
        boundaries, then performs one exact distributed reduction for the full
        window. Each metric is averaged by its own count because task-specific
        metrics can occur at different frequencies. Boundaries use the absolute
        iteration, so a non-boundary resume produces one shorter first window;
        its statistics remain exact because the callback tracks the actual
        number of accumulated optimizer steps.

        Args:
            model: The model.
            data_batch: Input data batch.
            output_batch: Output from training_step.
            loss: Loss tensor.
            iteration: Current iteration.
        """
        self._optimizer_steps_accumulated += 1
        if iteration % self.distributed_reduce_interval != 0:
            return

        optimizer_steps_accumulated = self._optimizer_steps_accumulated
        reduction_device = loss.device if isinstance(loss, torch.Tensor) else torch.device("cpu")

        sum_reduce_values: dict[str, torch.Tensor] = {}
        max_reduce_values: dict[str, torch.Tensor] = {}
        min_reduce_values: dict[str, torch.Tensor] = {}

        for key, value in self._accumulated_metrics.items():
            sum_reduce_values[f"metric_sum::{key}"] = value
            sum_reduce_values[f"metric_count::{key}"] = torch.tensor(
                float(self._metric_counts[key]),
                device=reduction_device,
                dtype=torch.float32,
            )

        for key, value in self._weighted_metric_sums.items():
            sum_reduce_values[f"weighted_sum::{key}"] = value
            sum_reduce_values[f"weighted_weight::{key}"] = self._weighted_metric_weights[key]

        for key, value in self._task_loss_sums.items():
            sum_reduce_values[f"task_loss_sum::{key}"] = value
            sum_reduce_values[f"task_loss_count::{key}"] = torch.tensor(
                float(self._task_loss_counts[key]),
                device=reduction_device,
                dtype=torch.float32,
            )

        if self._loss_sum is not None and self._loss_count > 0:
            sum_reduce_values["train_loss_sum"] = self._loss_sum
            sum_reduce_values["train_loss_count"] = torch.tensor(
                float(self._loss_count),
                device=reduction_device,
                dtype=torch.float32,
            )

        exposure_reduce_values = {
            f"throughput_sum::{key}": value
            for counts in (self._batch_token_counts, self._batch_sample_counts)
            for key, value in counts.items()
        }

        for key, value in self._max_metrics.items():
            max_reduce_values[key] = value

        for key, value in self._min_metrics.items():
            min_reduce_values[key] = value

        max_reduce_keys = list(max_reduce_values)
        min_reduce_keys = list(min_reduce_values)

        step_time = None
        if self._step_start_time is not None:
            window_elapsed = time.monotonic() - self._step_start_time
            if window_elapsed > 0:
                step_time = window_elapsed / float(optimizer_steps_accumulated)
                step_time_tensor = torch.tensor(
                    step_time,
                    device=reduction_device,
                    dtype=torch.float32,
                )  # []
                sum_reduce_values["throughput/step_time_sec"] = step_time_tensor
                max_reduce_values["throughput/step_time_sec"] = step_time_tensor

        if self._dataloader_elapsed > 0:
            dataloader_time_tensor = torch.tensor(
                self._dataloader_elapsed / float(optimizer_steps_accumulated),
                device=reduction_device,
                dtype=torch.float32,
            )  # []
            sum_reduce_values["throughput/dataloader_time_sec"] = dataloader_time_tensor
            max_reduce_values["throughput/dataloader_time_sec"] = dataloader_time_tensor

        reduction_union_keys = self._resolve_batched_reduce_keys(
            [sum_reduce_values, max_reduce_values, min_reduce_values, exposure_reduce_values]
        )
        reduced_sums = self._batched_reduce_tensor_map(
            sum_reduce_values,
            op=dist.ReduceOp.SUM,
            device=reduction_device,
            keys=reduction_union_keys,
        )
        reduced_max = self._batched_reduce_tensor_map(
            max_reduce_values,
            op=dist.ReduceOp.MAX,
            device=reduction_device,
            keys=reduction_union_keys,
        )
        reduced_min = self._batched_reduce_tensor_map(
            min_reduce_values,
            op=dist.ReduceOp.MIN,
            device=reduction_device,
            keys=reduction_union_keys,
        )
        reduced_exposure = self._batched_reduce_tensor_map(
            exposure_reduce_values,
            op=dist.ReduceOp.SUM,
            device=reduction_device,
            dtype=torch.float64,
            keys=reduction_union_keys,
        )

        # Average the accumulated metrics (per-metric averaging)
        reduced_metric_keys = [
            key.removeprefix("metric_sum::") for key in reduced_sums if key.startswith("metric_sum::")
        ]
        if reduced_metric_keys:
            averaged_metrics = {
                key: float(
                    (reduced_sums[f"metric_sum::{key}"] / reduced_sums[f"metric_count::{key}"].clamp(min=1.0))
                    .detach()
                    .cpu()
                )
                for key in reduced_metric_keys
            }
        else:
            # Fallback to current batch if no accumulation happened
            loss_dict = output_batch.get("loss_dict", {})
            averaged_metrics = {}
            fallback_device = loss.device if isinstance(loss, torch.Tensor) else torch.device("cpu")
            for key, value in loss_dict.items():
                scalar_value = self._to_scalar_tensor(value, fallback_device)
                if scalar_value is not None:
                    averaged_metrics[key] = float(scalar_value.detach().cpu())

        reduced_weighted_keys = [
            key.removeprefix("weighted_sum::") for key in reduced_sums if key.startswith("weighted_sum::")
        ]
        for key in reduced_weighted_keys:
            global_weight = reduced_sums[f"weighted_weight::{key}"]
            if float(global_weight.detach().cpu()) > 0.0:
                averaged_metrics[key] = float(
                    (reduced_sums[f"weighted_sum::{key}"] / global_weight.clamp(min=1.0)).detach().cpu()
                )

        reduced_task_loss_keys = [
            key.removeprefix("task_loss_sum::") for key in reduced_sums if key.startswith("task_loss_sum::")
        ]
        for key in reduced_task_loss_keys:
            averaged_metrics[key] = float(
                (reduced_sums[f"task_loss_sum::{key}"] / reduced_sums[f"task_loss_count::{key}"].clamp(min=1.0))
                .detach()
                .cpu()
            )

        for key in max_reduce_keys:
            averaged_metrics[key] = float(reduced_max[key].detach().cpu())

        for key in min_reduce_keys:
            averaged_metrics[key] = float(reduced_min[key].detach().cpu())

        for key, value in list(averaged_metrics.items()):
            if key.endswith("/itg_loss"):
                averaged_metrics[key.replace("/itg_loss", "/itg_perplexity")] = min(math.exp(value), 1e4)

        if "train_loss_sum" in reduced_sums and "train_loss_count" in reduced_sums:
            averaged_metrics["train/loss"] = float(
                (reduced_sums["train_loss_sum"] / reduced_sums["train_loss_count"].clamp(min=1.0)).detach().cpu()
            )
        elif isinstance(loss, torch.Tensor):
            averaged_metrics["train/loss"] = float(loss.detach().cpu())

        reduced_throughput_keys = sorted(
            key.removeprefix("throughput_sum::") for key in reduction_union_keys if key.startswith("throughput_sum::")
        )

        # Compute throughput metrics
        if step_time is not None and "throughput/step_time_sec" in reduced_max:
            step_time_global = float(reduced_max["throughput/step_time_sec"].detach().cpu())
            if step_time_global > 0:
                averaged_metrics["throughput/step_time_sec"] = step_time_global
                world_size = max(distributed.get_world_size(), 1)
                step_time_mean = float(reduced_sums["throughput/step_time_sec"].detach().cpu()) / world_size
                if step_time_mean > 0:
                    averaged_metrics["throughput/step_time_sec_max_over_mean"] = step_time_global / step_time_mean
                token_throughput_keys = [key for key in reduced_throughput_keys if "tokens" in key or "patches" in key]
                sample_throughput_keys = [key for key in reduced_throughput_keys if key not in token_throughput_keys]
                throughput_window_elapsed = step_time_global * float(optimizer_steps_accumulated)
                for key in token_throughput_keys:
                    global_total = float(reduced_exposure[f"throughput_sum::{key}"].detach().cpu())
                    averaged_metrics[f"throughput/{key}_per_sec"] = global_total / throughput_window_elapsed
                    averaged_metrics[f"throughput/{key}_per_sec_per_gpu"] = (
                        global_total / world_size / throughput_window_elapsed
                    )
                for key in sample_throughput_keys:
                    global_total = float(reduced_exposure[f"throughput_sum::{key}"].detach().cpu())
                    averaged_metrics[f"throughput/{key}_per_sec"] = global_total / throughput_window_elapsed
                    averaged_metrics[f"throughput/{key}_per_sec_per_gpu"] = (
                        global_total / world_size / throughput_window_elapsed
                    )

        if "throughput/dataloader_time_sec" in reduced_max:
            world_size = max(distributed.get_world_size(), 1)
            dataloader_time_max = float(reduced_max["throughput/dataloader_time_sec"].detach().cpu())
            dataloader_time_mean = float(reduced_sums["throughput/dataloader_time_sec"].detach().cpu()) / world_size
            averaged_metrics["throughput/dataloader_time_sec"] = dataloader_time_max
            if dataloader_time_mean > 0:
                averaged_metrics["throughput/dataloader_time_sec_max_over_mean"] = (
                    dataloader_time_max / dataloader_time_mean
                )

        # Reset throughput trackers
        self._step_start_time = None
        self._dataloader_start_time = None
        self._dataloader_elapsed = 0.0
        self._batch_token_counts = {}
        self._batch_sample_counts = {}

        if distributed.is_rank0():
            loss_metrics = {
                key: value
                for key, value in averaged_metrics.items()
                if key == "train/loss" or key.rsplit("/", 1)[-1].endswith("_loss")
            }
            nonfinite_loss_metrics = {key: value for key, value in loss_metrics.items() if not math.isfinite(value)}
            if nonfinite_loss_metrics:
                raise RuntimeError(f"Tokenizer training window contains non-finite losses: {nonfinite_loss_metrics!r}.")

        # Log to W&B at each distributed reduction boundary.
        if self.log_to_wandb and HAS_WANDB and wandb.run is not None:
            wandb.log(averaged_metrics, step=iteration)

        # Log to console (every log_interval steps)
        if iteration % self.log_interval == 0 and distributed.is_rank0():
            loss_parts = []
            for k, v in sorted(averaged_metrics.items()):
                if k.endswith("/total_loss"):
                    # Extract task name (e.g., "image_text" from "image_text/total_loss")
                    task = k.rsplit("/", 1)[0]
                    loss_parts.append(f"{task}={v:.4f}")
            if loss_parts:
                logging.info(f"[Iter {iteration}] loss: {', '.join(loss_parts)}")

        # Reset accumulators for next optimizer step
        self._accumulated_metrics = {}
        self._metric_counts = {}
        self._weighted_metric_sums = {}
        self._weighted_metric_weights = {}
        self._max_metrics = {}
        self._min_metrics = {}
        self._task_loss_sums = {}
        self._task_loss_counts = {}
        self._loss_sum = None
        self._loss_count = 0
        self._optimizer_steps_accumulated = 0

    def on_training_step_batch_start(
        self,
        model: Any,
        data: dict[str, torch.Tensor],
        iteration: int = 0,
    ) -> None:
        """Ensure non-standard trainer flows still start a per-step timer.

        The tokenizer trainer normally starts this timer before fetching the
        first micro-batch so throughput includes dataloader stalls. This hook is
        retained as a fallback for flows that bypass the dataloading callbacks.

        Args:
            model: The model.
            data: Input data batch.
            iteration: Current iteration.
        """
        # Start timer once per optimizer step.
        if self._step_start_time is None:
            self._step_start_time = time.monotonic()

    def on_before_dataloading(self, iteration: int = 0) -> None:
        """Start end-to-end step timing and one micro-batch fetch timer."""
        del iteration
        start_time = time.monotonic()
        if self._step_start_time is None:
            self._step_start_time = start_time
        self._dataloader_start_time = start_time

    def on_after_dataloading(self, iteration: int = 0) -> None:
        """Accumulate one micro-batch fetch into the current optimizer step."""
        del iteration
        if self._dataloader_start_time is None:
            return
        self._dataloader_elapsed += time.monotonic() - self._dataloader_start_time
        self._dataloader_start_time = None


__all__ = ["MetricsLoggingCallback"]
