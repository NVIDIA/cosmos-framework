# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import torch
import torch.distributed as dist
import torch.utils.data

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.base import PipelineBase


def _debug_enabled() -> bool:
    """Whether ``log.debug`` will emit, so callers can skip building expensive messages."""
    return log.LEVEL in ("TRACE", "DEBUG")


@dataclass
class _LossRecord:
    loss: torch.Tensor | float = 0
    iter_count: int = 0
    name: str | None = None

    def reset(self) -> None:
        self.loss = 0
        self.iter_count = 0

    def local_average(self) -> torch.Tensor:
        """This rank's mean loss as a 0-dim float32 tensor, before any cross-rank reduction.

        Returns NaN when nothing was recorded, which is how the caller masks this rank out
        of the average. Deliberately free of ``.item()`` so that a caller reducing many
        records pays one device synchronization for the whole batch instead of one per
        record; see ``_reduce_batched``. The float32 cast makes records stackable even when
        an accumulator kept the model's own dtype, as the per-sequence losses do.
        """
        if self.iter_count == 0:
            return torch.tensor(float("nan"), device="cuda")
        return (self.loss.mean() / self.iter_count).to(torch.float32)

    def get_stat(self, return_valid_mask_sum: bool = False) -> Tuple[float, float]:
        if self.iter_count == 0:
            self.loss = torch.tensor([float("nan")], device="cuda")
            self.iter_count = 1
        self.loss = self.loss.mean()
        avg_loss_tensor = self.loss / self.iter_count
        # Create a mask (1 if valid, 0 if NaN or Inf)
        valid_mask = torch.isfinite(avg_loss_tensor).float()

        # Each interpolation below reads a device tensor and so blocks on the GPU. The
        # message is discarded unless DEBUG is on, so build it only when it will be seen.
        debug = self.name is not None and _debug_enabled()
        msg_str = ""
        if debug:
            msg_str = f"{self.name}: sum_loss={self.loss.item()}/iter_count={self.iter_count}="
            msg_str += f"avg_loss={avg_loss_tensor.item()}, valid_mask={valid_mask.item()}, "

        # Replace NaN/Inf with 0 to avoid affecting sum
        avg_loss_tensor = torch.where(
            torch.isfinite(avg_loss_tensor), avg_loss_tensor, torch.zeros_like(avg_loss_tensor)
        )

        # Reduce across all ranks
        dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)  # Sum of valid losses
        dist.all_reduce(valid_mask, op=dist.ReduceOp.SUM)  # Count of valid losses
        if debug:
            msg_str += f" | all_reduce: avg_loss={avg_loss_tensor.item()}, valid_mask={valid_mask.item()}"
        # Compute final average, avoiding division by zero
        valid_mask_sum = valid_mask.item()
        if valid_mask_sum > 0:
            final_avg_loss = (avg_loss_tensor / valid_mask).item()
        else:
            final_avg_loss = 0.0  # Default to zero if all values were invalid
            valid_mask_sum = 0

        avg_loss = final_avg_loss
        if debug:
            msg_str += f" | final: avg_loss={final_avg_loss}"
            log.debug(msg_str, rank0_only=False)
        self.reset()
        if return_valid_mask_sum:
            return avg_loss, valid_mask_sum
        else:
            return avg_loss


def _reduce_batched(
    local_averages: list[torch.Tensor], extra_sums: torch.Tensor
) -> Tuple[list[Tuple[float, float]], list[float]]:
    """Sum-reduce every entry of ``local_averages`` and ``extra_sums`` in one collective.

    ``_LossRecord.get_stat`` issues two all-reduces and several device synchronizations per
    record. Recipes keep one record per dataset and can have hundreds, so calling it in a
    loop costs O(datasets) four-byte collectives per log step; at large world sizes the
    launch latency of those collectives, not the data, dominates the step. Packing the
    batch into a single tensor leaves the arithmetic unchanged while making the cost
    independent of how many records there are.

    Every rank must pass the entries in the same order for the reduction to line up.

    Returns one ``(avg_loss, valid_rank_count)`` pair per entry, matching what
    ``get_stat(return_valid_mask_sum=True)`` would have produced, plus the reduced
    ``extra_sums``. Records are not reset; the caller owns their lifetime.
    """
    count = len(local_averages)
    if count:
        averages = torch.stack(local_averages)
    else:
        averages = torch.empty(0, dtype=torch.float32, device=extra_sums.device)
    # A rank that recorded nothing for an entry reports NaN; masking it out keeps it from
    # dragging the average toward zero, and the mask doubles as the divisor.
    finite = torch.isfinite(averages)
    packed = torch.cat(
        [
            torch.where(finite, averages, torch.zeros_like(averages)),
            finite.to(torch.float32),
            extra_sums.to(torch.float32),
        ]
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)

    # The single device-to-host copy for the whole batch. Every read below hits host
    # memory and so does not synchronize.
    host = packed.cpu()
    stats: list[Tuple[float, float]] = []
    for index in range(count):
        valid_rank_count = host[count + index].item()
        stats.append((host[index].item() / valid_rank_count if valid_rank_count > 0 else 0.0, valid_rank_count))
    return stats, host[2 * count :].tolist()


# Each stream's flow-matching loss and the modalities whose loss targets it covers.
_STREAM_LOSS_MODALITIES: dict[str, tuple[str, ...]] = {
    "flow_matching_loss_vision": ("image", "video"),
    "flow_matching_loss_action": ("action",),
    "flow_matching_loss_sound": ("sound",),
    "flow_matching_loss_lidar": ("lidar",),
    "flow_matching_loss_radar": ("radar",),
}


class WandbCallback(Callback):
    """Log training loss and per-dataset metrics to W&B.

    With ``use_outer_row``, ``train_per_data/<row>`` pools the supervised objective
    across every microbatch and rank by the trained outer row. Token mode uses one
    token mean, sample mode sums the per-modality sample means, and local mode
    averages packs. Auxiliary MoE load-balancing loss is excluded. Legacy mixed-pack
    logging assigned the trainer's total loss (including MoE) to the final microbatch's
    row at step end and averaged across logged steps and participating ranks.
    """

    def __init__(
        self,
        logging_iter_multipler: int = 1,
        save_logging_iter_multipler: int = 1,
        save_s3: bool = False,
        *,
        use_outer_row: bool = False,
    ) -> None:
        super().__init__()
        self.use_outer_row = use_outer_row
        self._row_totals: dict[str, torch.Tensor] = {}
        self.final_loss_log = _LossRecord()
        self.final_loss_log_per_dataset = {}
        self.final_all_loss_log = {}
        self.logging_iter_multipler = logging_iter_multipler
        self.save_logging_iter_multipler = save_logging_iter_multipler
        assert self.logging_iter_multipler > 0, "logging_iter_multipler should be greater than 0"
        self.save_s3 = save_s3
        self.wandb_extra_tag = f"@{logging_iter_multipler}" if logging_iter_multipler > 1 else ""
        self.name = "wandb_loss_log" + self.wandb_extra_tag
        self.unstable_count = torch.zeros(1, device="cuda")
        self._objective_numerator: torch.Tensor | None = None
        self._objective_denominator: torch.Tensor | None = None
        # Per stream in _STREAM_LOSS_MODALITIES: its loss summed over this rank's microbatches that trained it, and how
        # many microbatches those were.
        self._trained_stream_loss_sums = torch.zeros(len(_STREAM_LOSS_MODALITIES), device="cuda")  # [S]
        self._trained_stream_step_counts = torch.zeros(len(_STREAM_LOSS_MODALITIES), device="cuda")  # [S]
        # Dataset names and loss keys seen by any rank (see _union_names_across_ranks).
        self._union_names: dict[str, set[str]] | None = None
        self._union_names_sorted: dict[str, list[str]] = {"datasets": [], "loss_keys": [], "rows": []}

    def _union_names_across_ranks(self) -> tuple[list[str], list[str], list[str], int]:
        """Dataset names and loss keys seen by any rank, each in an order every rank agrees on.

        Every rank packs one slot per name into the same all_reduce, so the ranks must agree
        on the names: a loss key only some ranks produce (e.g. a metric present only for some
        batches) would otherwise give the ranks different-sized tensors. The unions only change
        when some rank meets a new name, which after warm-up is rare, so the
        ``all_gather_object`` that exchanges the names is skipped unless it would actually learn
        something. Whether to refresh has to be agreed on collectively: if ranks decided locally
        they would disagree about which collectives to run and deadlock.
        """
        local_names = {
            "datasets": set(self.final_loss_log_per_dataset),
            "loss_keys": set(self.final_all_loss_log),
            "rows": set(self._row_totals),
        }
        distributed_run = dist.is_available() and dist.is_initialized()
        stale = self._union_names is None or any(
            not names.issubset(self._union_names[kind]) for kind, names in local_names.items()
        )
        # Include the producer's row width in the existing vote so ranks with no rows can pad correctly.
        row_width = max((stats.shape[1] for stats in self._row_totals.values()), default=0)
        if distributed_run:
            vote = self.unstable_count.new_tensor([float(stale), float(row_width)])
            dist.all_reduce(vote, op=dist.ReduceOp.MAX)
            refresh, width = vote.tolist()
            stale, row_width = bool(refresh), int(width)
        if stale:
            local_sorted = {kind: sorted(names) for kind, names in local_names.items()}
            if distributed_run:
                gathered: list[dict[str, list[str]] | None] = [None for _ in range(dist.get_world_size())]
                dist.all_gather_object(gathered, local_sorted)
            else:
                gathered = [local_sorted]
            self._union_names = {kind: {name for names in gathered for name in names[kind]} for kind in local_names}
            # Sorted, so every rank packs the same name into the same slot. This is very important!
            self._union_names_sorted = {kind: sorted(names) for kind, names in self._union_names.items()}
        return (
            self._union_names_sorted["datasets"],
            self._union_names_sorted["loss_keys"],
            self._union_names_sorted["rows"],
            row_width,
        )

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Accumulate supervised MoT row, VLM objective, and trained-stream loss statistics from every microbatch."""
        row = output_batch.get("_outer_dataloader_row")
        if self.use_outer_row and row is not None:
            # The CP owner's whole pack belongs to this row. Its source samples may train different tasks.
            stats = output_batch["_row_objective_stats"]  # [2, terms] local sums and counts
            if row not in self._row_totals:
                self._row_totals[row] = torch.zeros_like(stats, dtype=torch.float64)
            totals = self._row_totals[row]
            if totals.shape[1] < stats.shape[1]:
                totals = self._row_totals[row] = torch.nn.functional.pad(totals, (0, stats.shape[1] - totals.shape[1]))
            totals[:, : stats.shape[1]].add_(stats.detach())

        objective_numerator = output_batch.get("train_objective_numerator")
        objective_denominator = output_batch.get("train_objective_denominator")
        if objective_numerator is not None and objective_denominator is not None:
            if self._objective_numerator is None:
                self._objective_numerator = objective_numerator.detach().clone()
                self._objective_denominator = objective_denominator.detach().clone()
            else:
                self._objective_numerator.add_(objective_numerator)
                assert self._objective_denominator is not None
                self._objective_denominator.add_(objective_denominator)

        # Counting a microbatch without a stream's loss targets as a zero makes a rare stream's loss read as small as
        # it is rare. ``<loss>_when_trained`` averages it over only the microbatches that trained the stream, including
        # earlier gradient-accumulation microbatches whose outputs never reach ``on_training_step_end``.
        target_presence = output_batch.get("_modality_target_presence")
        if target_presence is not None:
            for index, (key, modalities) in enumerate(_STREAM_LOSS_MODALITIES.items()):
                if key in output_batch and any(target_presence.get(modality, False) for modality in modalities):
                    self._trained_stream_loss_sums[index] += output_batch[key].detach().float()
                    self._trained_stream_step_counts[index] += 1

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if torch.isnan(loss) or torch.isinf(loss):
            log.critical(
                f"Unstable loss {loss} at iteration {iteration}",
                rank0_only=False,
            )
            self.unstable_count += 1

        dataset_name = []
        if not self.use_outer_row:
            dataset_name = data_batch.get("dataset_name", "default")
            if isinstance(dataset_name, list):
                dataset_name = list(set(dataset_name))
            elif dataset_name == "default" and "__url__" in data_batch:
                dataset_name = ["/".join(data_batch["__url__"][0].split("/")[:-1])]

        for single_dataset_name in dataset_name:
            if single_dataset_name not in self.final_loss_log_per_dataset:
                self.final_loss_log_per_dataset[single_dataset_name] = _LossRecord()
                self.final_loss_log_per_dataset[single_dataset_name].name = single_dataset_name
            self.final_loss_log_per_dataset[single_dataset_name].loss += loss.detach().float()
            self.final_loss_log_per_dataset[single_dataset_name].iter_count += 1

        # VLM: per-sequence loss normalization using token counts when available
        if "avg_num_assistant_tokens" in output_batch:
            per_seq_loss = (
                loss
                * output_batch["avg_num_assistant_tokens"]
                * output_batch["batch_size_local"]
                / output_batch["current_num_assistant_tokens"]
            )
            per_seq_key = f"per_seq/{dataset_name}"
            if per_seq_key not in self.final_loss_log_per_dataset:
                self.final_loss_log_per_dataset[per_seq_key] = _LossRecord()
                self.final_loss_log_per_dataset[per_seq_key].name = per_seq_key
            self.final_loss_log_per_dataset[per_seq_key].loss += per_seq_loss
            self.final_loss_log_per_dataset[per_seq_key].iter_count += 1

        self.final_loss_log.loss += loss.detach().float()
        self.final_loss_log.iter_count += 1

        for key in output_batch.keys():
            # Curve can be plotted only on aggregated loss, not per-instance loss
            if not key.startswith("_") and "loss" in key and "per_instance" not in key:
                if key not in self.final_all_loss_log:
                    self.final_all_loss_log[key] = _LossRecord()
                self.final_all_loss_log[key].loss += output_batch[key].detach().float()
                self.final_all_loss_log[key].iter_count += 1

        if iteration % (self.config.trainer.logging_iter * self.logging_iter_multipler) == 0:
            # Step 1: agree on the dataset names and loss keys, so every rank packs the same
            # entries in the same slots below.
            union_dataset_names, detail_keys, rows, row_width = self._union_names_across_ranks()
            for key in detail_keys:
                # A key this rank never produced gets an empty record, which reports NaN.
                self.final_all_loss_log.setdefault(key, _LossRecord())

            # Step 2: collect every per-rank average without touching the host. Ranks that
            # never saw a dataset or loss key contribute NaN and are masked out by the reduction.
            missing = loss.new_tensor(float("nan"), dtype=torch.float32)
            local_averages = [self.final_loss_log.local_average()]
            local_averages += [self.final_all_loss_log[key].local_average() for key in detail_keys]
            for dataset_name in union_dataset_names:
                record = self.final_loss_log_per_dataset.get(dataset_name)
                local_averages.append(missing if record is None else record.local_average())

            # Step 3: the scalars ride along in the same collective rather than paying for
            # three more of their own. So do the per-stream loss sums and trained-step counts. Ranks train a
            # sparse stream on different numbers of steps, so summing both before dividing weighs every step that
            # trained it equally, where an average of the ranks' means would weigh a rank's single step as
            # much as another rank's nine.
            has_objective = self._objective_numerator is not None
            zero = loss.new_zeros((), dtype=torch.float32)
            extra_sums = torch.cat(
                [
                    torch.stack(
                        [
                            self.unstable_count.reshape(()).to(torch.float32),
                            self._objective_numerator.sum().to(torch.float32) if has_objective else zero,
                            self._objective_denominator.sum().to(torch.float32) if has_objective else zero,
                        ]
                    ),
                    self._trained_stream_loss_sums,
                    self._trained_stream_step_counts,
                ]
            )

            stats, reduced_extra_sums = _reduce_batched(local_averages, extra_sums)
            unstable_count, objective_numerator, objective_denominator = reduced_extra_sums[:3]
            stream_count = len(_STREAM_LOSS_MODALITIES)
            trained_stream_loss_sums = reduced_extra_sums[3 : 3 + stream_count]
            trained_stream_step_counts = reduced_extra_sums[3 + stream_count :]
            self.final_loss_log.reset()
            for key in detail_keys:
                self.final_all_loss_log[key].reset()
            self._trained_stream_loss_sums.zero_()
            self._trained_stream_step_counts.zero_()

            avg_final_loss = stats[0][0]
            # A key no rank measured this window is left out rather than logged as 0.
            avg_final_all_loss = {
                key: stats[1 + offset][0] for offset, key in enumerate(detail_keys) if stats[1 + offset][1] > 0
            }
            # Likewise a stream no step trained this window.
            for key, loss_sum, step_count in zip(
                _STREAM_LOSS_MODALITIES, trained_stream_loss_sums, trained_stream_step_counts, strict=True
            ):
                if step_count > 0:
                    avg_final_all_loss[f"{key}_when_trained"] = loss_sum / step_count

            avg_final_loss_per_dataset = {}
            dataset_offset = 1 + len(detail_keys)
            for offset, dataset_name in enumerate(union_dataset_names):
                avg_loss, valid_mask_sum = stats[dataset_offset + offset]
                if valid_mask_sum > 0:
                    avg_final_loss_per_dataset[dataset_name] = avg_loss

            if rows:
                # Sum before dividing so ranks and microbatches contribute their actual token/sample counts.
                # A missing row contributes zeros in the same slot on every rank.
                totals = loss.new_zeros((len(rows), 2, row_width), dtype=torch.float64)
                for index, name in enumerate(rows):
                    if name in self._row_totals:
                        local = self._row_totals[name]
                        totals[index, :, : local.shape[1]].copy_(local)
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(totals)
                numerators, denominators = totals.cpu().unbind(dim=1)
                row_means = (numerators / denominators.clamp_min(1)).sum(dim=1)
                for name, mean, count in zip(rows, row_means, denominators.sum(dim=1), strict=True):
                    if count > 0:
                        avg_final_loss_per_dataset[name] = mean.item()
                self._row_totals.clear()

            exact_objective: float | None = None
            if has_objective:
                exact_objective = objective_numerator / max(objective_denominator, 1e-8)

            if distributed.is_rank0() and wandb.run is not None:
                info = {}
                info.update(
                    {
                        f"train{self.wandb_extra_tag}/loss": (
                            exact_objective if exact_objective is not None else avg_final_loss
                        ),
                        f"train{self.wandb_extra_tag}/unstable_count": unstable_count,
                        "iteration": iteration,
                    }
                )
                if exact_objective is not None:
                    info[f"train{self.wandb_extra_tag}/loss_avg"] = exact_objective
                for key, loss in avg_final_all_loss.items():
                    info.update(
                        {
                            f"train{self.wandb_extra_tag}_detail/{key}": loss,
                        }
                    )
                modality_loss_keys = {
                    "vision_loss": "flow_matching_loss_vision",
                    "lidar_loss": "flow_matching_loss_lidar",
                }
                for log_key, output_key in modality_loss_keys.items():
                    if output_key in avg_final_all_loss:
                        info[f"train{self.wandb_extra_tag}/{log_key}"] = avg_final_all_loss[output_key]
                for dataset_name, loss in avg_final_loss_per_dataset.items():
                    tag = ""
                    if "per_seq" in dataset_name:
                        tag = "_per_seq"
                        dataset_name = dataset_name.replace("per_seq/", "")
                    info.update(
                        {
                            f"train{self.wandb_extra_tag}_per_data{tag}/{dataset_name}": loss,
                        }
                    )
                if self.save_s3:
                    if (
                        iteration
                        % (
                            self.config.trainer.logging_iter
                            * self.logging_iter_multipler
                            * self.save_logging_iter_multipler
                        )
                        == 0
                    ):
                        easy_io.dump(
                            info,
                            f"s3://rundir/{self.name}/Train_Iter{iteration:09d}.json",
                        )

                if wandb:
                    wandb.log(info, step=iteration)

            # reset unstable count
            self.unstable_count.zero_()
            self._objective_numerator = None
            self._objective_denominator = None
            self.final_loss_log_per_dataset = {}
