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

"""UniAE (visual tokenizer) training executor: the objective, the training and validation steps, the hooks, the
optimizer construction and the EMA policy of the split ``uniae/model.py`` ``TokenizerModel`` (OWNERSHIP_MAP M-5.2;
RF-024T P3 U2).

RF-024T phase P1 placed the two reserved training-batch keys here, which the family Trainer extension (``trainer.py``)
shares with the objective. The executor owns no parameters and no settings of its own: every member reads and writes
the pipeline's state through ``self.pipeline``, so the registered modules, buffers, EMA tracker and evaluation
attributes stay on the pipeline object under their source names (RF-024T F4, decision D-P2-2).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import timedelta
from typing import Any

import attrs
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger as logging

from cosmos_framework.configs.core import LazyDict
from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    get_image_reconstruction_metric_resize_target,
)
from cosmos_framework.generation.diffusion.noise import interpolate_latent_noise
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
    RQBottleneck,
)
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import stack_with_bounded_inputs
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.optimization.ema import TokenizerEMAModelTracker
from cosmos_framework.trainer.optimization.tokenizer.uniae import CosineWithEndLR, create_param_groups
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import DistributedAdapter
from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import (
    COORDS_KEY,
    FEATS_KEY,
    RESOLVED_TASK_TYPE_KEY,
    TASK_TYPE_KEY,
    TokenizerPipeline,
)

# Try to import FusedAdam for faster training
try:
    from cosmos_framework.trainer.optimization.tokenizer.fused_adam import FusedAdam

    HAS_FUSED_ADAM = True
except ImportError:
    HAS_FUSED_ADAM = False
    logging.warning("FusedAdam not available. Using AdamW instead.")

# Muon uses Transformer Engine for its auxiliary AdamW update. Keep the import
# optional so CPU-only tokenizer tooling can still import this module.
try:
    from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW
except ImportError:
    MuonWithAuxAdamW = None

# Shape-batched Muon shares the same optional Transformer Engine dependency.
try:
    from cosmos_framework.trainer.optimization.tokenizer.uniae_batched_muon_with_aux_adamw import (
        BatchedMuonWithAuxAdamW,
    )
except ImportError:
    BatchedMuonWithAuxAdamW = None

# Dion2 shares Muon's auxiliary Transformer Engine dependency. Keep its import
# optional for the same CPU-only tokenizer tooling path.
try:
    from cosmos_framework.trainer.optimization.tokenizer.uniae_dion2_with_aux_adamw import (
        Dion2WithAuxAdamW,
    )
except ImportError:
    Dion2WithAuxAdamW = None

TEXT_INPUTS_KEY = "text_inputs"


TEXT_TARGETS_KEY = "text_targets"


IMAGE_PATCH_INDICES_KEY = "image_patch_indices"


TOKENBENCH_PAD_FRAMES_KEY = "tokenbench_pad_frames"


TOKENBENCH_ENCODE_CHUNK_SIZE_BEFORE_PADDING_KEY = "tokenbench_encode_chunk_size_before_padding"


TOKENBENCH_PIXEL_TRIM_KEY = "tokenbench_pixel_trim"


TOKENBENCH_ROBUSTNESS_ENABLED_KEY = "tokenbench_robustness_enabled"


TOKENBENCH_ROBUSTNESS_VISUALIZATION_KEY = "tokenbench_robustness_visualization"


PREFETCHED_DISTRIBUTED_NORMALIZERS_KEY = "_tokenizer_prefetched_distributed_normalizers"


LATENT_DENOISING_ACCUMULATION_SLOT_KEY = "_tokenizer_latent_denoising_accumulation_slot"


STATELESS_LATENT_DENOISING_RNG_VERSION = "cosmos3_tokenizer_latent_denoising_rng_v1"


_LATENT_DENOISING_SAMPLE_ID_TENSOR_KEYS = (
    "sample_rank",
    "sample_worker_id",
    "sample_epoch",
    "sample_index",
    "sample_resume_anchor_epoch",
    "sample_resume_anchor_index",
    "sample_resume_anchor_sample_offset",
)


_LATENT_DENOISING_SAMPLE_ID_LIST_KEYS = ("sample_stream_name", "sample_topology_fingerprint")


_SIGNED_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


def _prepare_image_reconstruction_metric_lists(
    task_type: str,
    img_list: list[torch.Tensor],
    rec_list: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Align image reconstructions and apply the task's metric spatial contract.

    Args:
        task_type: Normalized image-reconstruction task identity.
        img_list: Original images shaped ``[C,H,W]``.
        rec_list: Reconstructed images shaped ``[C,H,W]``.

    Returns:
        Original and reconstructed image lists at the metric resolution.
    """
    from cosmos_framework.data.tokenizer.visual.model_batch import (
        crop_tensors_to_match,
        resize_and_crop,
    )

    rec_list_cropped = crop_tensors_to_match(rec_list, img_list)  # [[C,H,W], ...]
    resize_target_length = get_image_reconstruction_metric_resize_target(task_type)
    if resize_target_length is None:
        return img_list, rec_list_cropped
    img_resized = resize_and_crop(  # [[C,256,256], ...]
        img_list,
        target_length=resize_target_length,
        crop="center",
    )
    rec_resized = resize_and_crop(  # [[C,256,256], ...]
        rec_list_cropped,
        target_length=resize_target_length,
        crop="center",
    )
    return img_resized, rec_resized


def _assert_finite_training_loss(loss: torch.Tensor, *, iteration: int, task_type: str) -> None:
    """Fail fast on a non-finite scalar loss without synchronizing every CUDA step."""
    is_finite = torch.isfinite(loss)  # []
    message = f"Non-finite loss detected at iter={iteration}, task_type={task_type}"
    if loss.is_cuda:
        torch._assert_async(is_finite, message)
    elif not bool(is_finite):
        raise RuntimeError(f"{message}: {loss.detach().float().item()}")


@attrs.frozen(slots=True)
class _LatentDenoisingValidationRegion:
    """Resolved geometry for fixed native-resolution full-field validation."""

    task_type: str
    metric_label: str
    image_height: int
    image_width: int
    spatial_block_size: int
    tail_fraction: float


@attrs.define(slots=False)
class _SparseStepInputs:
    """Resolved sparse inputs shared by model step methods."""

    feats: torch.Tensor
    coords: torch.Tensor
    x: Any
    x_input: Any | None
    task_type: str
    runtime_task_type: str
    dtype: torch.dtype


class TokenizerExecutor(Executor):
    """Objective of ``TokenizerPipeline``: UniAE reconstruction, perceptual, GAN, latent-denoising and text-decoder
    terms, the validation metrics, the hooks and the optimizer construction."""

    pipeline: TokenizerPipeline

    def __init__(self, pipeline: TokenizerPipeline, config: Any = None) -> None:
        # The source wrapper read every setting from its own config, which stays on the pipeline (D-P2-2).
        super().__init__(pipeline, config)

    def _select_reconstruction_latent(self, posterior: Any) -> torch.Tensor:  # returns: [N,C]
        """Select the configured clean reconstruction latent from one posterior."""
        mode = self.pipeline.config.reconstruction_latent_mode
        if mode == "sample":
            return posterior.sample()  # [N,C]
        if mode == "mean":
            return posterior.mode()  # [N,C]
        raise RuntimeError(f"Unsupported reconstruction_latent_mode reached training: {mode!r}.")

    @staticmethod
    def _latent_denoising_sample_identity(data_batch: dict[str, Any]) -> dict[str, list[int] | list[str]]:
        """Return the exact cursor identity for one consumed reconstruction batch."""
        required_keys = (*_LATENT_DENOISING_SAMPLE_ID_TENSOR_KEYS, *_LATENT_DENOISING_SAMPLE_ID_LIST_KEYS)
        missing_keys = [key for key in required_keys if key not in data_batch]
        if missing_keys:
            raise ValueError(
                "Stateless latent denoising requires complete no-replacement sample identity metadata; "
                f"missing {missing_keys}."
            )

        identity: dict[str, list[int] | list[str]] = {}
        vector_lengths: set[int] = set()
        for key in _LATENT_DENOISING_SAMPLE_ID_TENSOR_KEYS:
            value = data_batch[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Latent-denoising identity field {key!r} must be a tensor.")
            if value.ndim != 1 or value.dtype not in _SIGNED_INTEGER_DTYPES:
                raise ValueError(
                    f"Latent-denoising identity field {key!r} must be a one-dimensional signed-integer "
                    f"tensor, got shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}."
                )
            integer_values = [int(item) for item in value.detach().cpu().tolist()]
            if any(item < 0 for item in integer_values):
                raise ValueError(f"Latent-denoising identity field {key!r} contains a negative value.")
            identity[key] = integer_values
            vector_lengths.add(len(integer_values))

        for key in _LATENT_DENOISING_SAMPLE_ID_LIST_KEYS:
            value = data_batch[key]
            if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
                raise TypeError(f"Latent-denoising identity field {key!r} must be a list of non-empty strings.")
            identity[key] = value
            vector_lengths.add(len(value))

        if len(vector_lengths) != 1 or next(iter(vector_lengths), 0) <= 0:
            raise ValueError(
                f"Latent-denoising identity vectors must have one shared positive length, got {sorted(vector_lengths)}."
            )
        return identity

    def _build_latent_denoising_generator(
        self,
        *,
        data_batch: dict[str, Any],
        iteration: int,
        device: torch.device,
    ) -> torch.Generator:
        """Build a replayable local generator without consuming the global Torch RNG."""
        if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
            raise ValueError(f"Latent-denoising iteration must be a nonnegative integer, got {iteration!r}.")
        accumulation_slot = data_batch.get(LATENT_DENOISING_ACCUMULATION_SLOT_KEY)
        if isinstance(accumulation_slot, bool) or not isinstance(accumulation_slot, int) or accumulation_slot < 0:
            raise ValueError(
                "Stateless latent denoising requires a nonnegative integer accumulation slot, "
                f"got {accumulation_slot!r}."
            )
        task_type = data_batch.get(TASK_TYPE_KEY)
        if not isinstance(task_type, str) or not task_type:
            raise ValueError(f"Stateless latent denoising requires a non-empty task_type, got {task_type!r}.")
        payload = {
            "accumulation_slot": accumulation_slot,
            "base_seed": self.pipeline.config.latent_denoising.corruption_seed,
            "iteration": iteration,
            "sample_identity": self._latent_denoising_sample_identity(data_batch),
            "task_type": task_type,
            "version": STATELESS_LATENT_DENOISING_RNG_VERSION,
        }
        serialized_payload = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(serialized_payload).digest()
        generator_seed = int.from_bytes(digest[:8], byteorder="big", signed=False) & ((1 << 63) - 1)
        generator = torch.Generator(device=device)
        generator.manual_seed(generator_seed)
        return generator

    def _prepare_latent_denoising_input(
        self,
        *,
        clean_latent: torch.Tensor,  # [N,C]
        latent_template: Any,
        generator: torch.Generator,
    ) -> tuple[Any, dict[str, torch.Tensor]]:
        """Corrupt the selected clean latent in normalized space for reconstruction."""
        config = self.pipeline.config.latent_denoising
        clean_latent = clean_latent.float()  # [N,C]
        mean = self.pipeline._latent_denoising_mean.to(  # [C]
            device=clean_latent.device,
            dtype=clean_latent.dtype,
        )
        std = self.pipeline._latent_denoising_std.to(  # [C]
            device=clean_latent.device,
            dtype=clean_latent.dtype,
        )
        normalized_clean = (clean_latent - mean[None, :]) / std[None, :]  # [N,C]
        noise = (
            torch.randn(  # [N,C]
                normalized_clean.shape,
                device=normalized_clean.device,
                dtype=normalized_clean.dtype,
                generator=generator,
            )
            * config.noise_std
        )
        batch_size = int(latent_template.shape[0])
        corruption_level = torch.empty(  # [B]
            batch_size,
            device=clean_latent.device,
            dtype=torch.float32,
        ).uniform_(config.corruption_level_min, config.corruption_level_max, generator=generator)
        if config.clean_sample_probability > 0.0:
            clean_mask = (  # [B]
                torch.rand(
                    batch_size,
                    device=clean_latent.device,
                    dtype=torch.float32,
                    generator=generator,
                )
                < config.clean_sample_probability
            )
            corruption_level = torch.where(  # [B]
                clean_mask,
                torch.zeros_like(corruption_level),
                corruption_level,
            )
        batch_indices = latent_template.coords[:, 0].long()  # [N]
        normalized_noisy = interpolate_latent_noise(  # [N,C]
            normalized_clean,
            noise,
            corruption_level,
            batch_indices,
        )
        noisy_latent = (normalized_noisy * std[None, :] + mean[None, :]).to(  # [N,C]
            dtype=latent_template.feats.dtype
        )
        stats = {
            "level_mean": corruption_level.detach().mean(),  # []
            "clean_fraction": (corruption_level == 0).detach().float().mean(),  # []
        }
        return latent_template.replace(noisy_latent), stats

    @staticmethod
    def _format_corruption_level(level: float) -> str:
        """Return a concise W&B-safe corruption label."""
        return f"noise{level:g}".replace("-", "m").replace(".", "p")

    def _latent_denoising_validation_metric_labels(self) -> tuple[str, ...]:
        """Return the configured noisy points that contribute exact ROI metrics."""
        config = self.pipeline.config.latent_denoising.validation
        metric_levels = config.metric_corruption_levels
        if metric_levels is None:
            metric_levels = (max(config.corruption_levels),)
        return tuple(self._format_corruption_level(level) for level in metric_levels)

    def _latent_denoising_validation_region(
        self,
        task_type: str,
    ) -> _LatentDenoisingValidationRegion | None:
        """Resolve fixed native-resolution full-field validation for one task."""
        config = self.pipeline.config.latent_denoising.validation
        if task_type != config.task_type:
            return None
        return _LatentDenoisingValidationRegion(
            task_type=config.task_type,
            metric_label=config.metric_label,
            image_height=config.image_height,
            image_width=config.image_width,
            spatial_block_size=config.spatial_block_size,
            tail_fraction=config.tail_fraction,
        )

    def _build_latent_denoising_validation_noise(
        self,
        normalized_clean: torch.Tensor,  # [N,C]
        *,
        sample_key: str,
        chunk_start: int,
    ) -> torch.Tensor:  # returns [N,C]
        """Build deterministic noise from a stable sample key and temporal chunk."""
        seed_hasher = hashlib.blake2b(digest_size=8)
        seed_hasher.update(str(self.pipeline.config.latent_denoising.validation.noise_seed).encode("utf-8"))
        encoded_sample_key = sample_key.encode("utf-8")
        seed_hasher.update(len(encoded_sample_key).to_bytes(8, byteorder="big", signed=False))
        seed_hasher.update(encoded_sample_key)
        seed_hasher.update(int(chunk_start).to_bytes(8, byteorder="big", signed=False))
        noise_seed = int.from_bytes(seed_hasher.digest(), byteorder="big", signed=False) % (2**63 - 1)
        generator = torch.Generator(device=normalized_clean.device)
        generator.manual_seed(noise_seed)
        noise = torch.randn(  # [N,C]
            normalized_clean.shape,
            generator=generator,
            device=normalized_clean.device,
            dtype=normalized_clean.dtype,
        )
        return noise * self.pipeline.config.latent_denoising.noise_std  # [N,C]

    def _build_latent_denoising_validation_variants(
        self,
        latent_template: Any,
        *,
        sample_key: str,
        chunk_start: int,
    ) -> dict[str, Any]:
        """Build noisy versions of one already-encoded posterior-mean video chunk."""
        clean_latent = latent_template.feats.float()  # [N,C]
        mean = self.pipeline._latent_denoising_mean.to(  # [C]
            device=clean_latent.device,
            dtype=clean_latent.dtype,
        )
        std = self.pipeline._latent_denoising_std.to(  # [C]
            device=clean_latent.device,
            dtype=clean_latent.dtype,
        )
        normalized_clean = (clean_latent - mean[None, :]) / std[None, :]  # [N,C]
        batch_indices = latent_template.coords[:, 0].long()  # [N]
        if int(latent_template.shape[0]) != 1 or bool((batch_indices != 0).any().item()):
            raise ValueError("Fixed TokenBench latent-denoising validation requires one encoded video at a time.")
        noise = self._build_latent_denoising_validation_noise(  # [N,C]
            normalized_clean,
            sample_key=sample_key,
            chunk_start=chunk_start,
        )
        latent_variants: dict[str, Any] = {}
        for level in self.pipeline.config.latent_denoising.validation.corruption_levels:
            corruption_level = torch.full(  # [1]
                (1,),
                level,
                device=normalized_clean.device,
                dtype=torch.float32,
            )
            normalized_noisy = interpolate_latent_noise(  # [N,C]
                normalized_clean,
                noise,
                corruption_level,
                batch_indices,
            )
            noisy_latent = (normalized_noisy * std[None, :] + mean[None, :]).to(  # [N,C]
                dtype=latent_template.feats.dtype
            )
            latent = latent_template.replace(noisy_latent)  # [B,*S,C]
            point_label = self._format_corruption_level(level)
            latent_variants[point_label] = latent
        return latent_variants

    def _compute_latent_denoising_validation_summaries(
        self,
        *,
        target: torch.Tensor,  # [...,3,H,W]
        clean_reconstruction: torch.Tensor,  # [...,3,H,W]
        noisy_reconstructions: dict[str, torch.Tensor],
        validation_region: _LatentDenoisingValidationRegion,
    ) -> tuple[dict[str, dict[str, float | int]], dict[str, list[int]]]:
        """Return exact full-field and tail MSE components for one fixed video."""

        def _validate_geometry(error: torch.Tensor) -> None:  # error: [B,T,3,H,W]
            image_height = int(error.shape[-2])
            image_width = int(error.shape[-1])
            expected_image_size = (validation_region.image_height, validation_region.image_width)
            if (image_height, image_width) != expected_image_size:
                raise ValueError(
                    "Latent-denoising validation received the wrong image geometry, got "
                    f"task={validation_region.task_type!r}, expected={expected_image_size}, "
                    f"actual=({image_height},{image_width})."
                )

        def _summary(values: torch.Tensor) -> dict[str, float | int]:  # values: [*]
            return {"sum": float(values.sum(dtype=torch.float64).item()), "count": values.numel()}

        def _maximum_summary(values: torch.Tensor) -> dict[str, float]:  # values: [*]
            return {"max": float(values.max().item())}

        def _block_mse(error: torch.Tensor) -> torch.Tensor:  # error: [B,T,3,H,W]
            _validate_geometry(error)
            block_size = validation_region.spatial_block_size
            batch_size, frame_count, _channels, image_height, image_width = error.shape
            pixel_mse = error.mean(dim=2)  # [B,T,H,W]
            return pixel_mse.reshape(  # [B,T,Hp,P,Wp,P]
                batch_size,
                frame_count,
                image_height // block_size,
                block_size,
                image_width // block_size,
                block_size,
            ).mean(dim=(3, 5))  # [B,T,Hp,Wp]

        def _tail_summary(values: torch.Tensor, *, largest: bool) -> dict[str, float | int]:  # values: [*]
            tail_count = max(1, math.ceil(validation_region.tail_fraction * values.numel()))
            selected = values.flatten().topk(tail_count, largest=largest).values  # [K]
            return _summary(selected)

        tail_percent = f"{100.0 * validation_region.tail_fraction:g}".replace(".", "p")
        global_label = validation_region.metric_label
        block_tail_label = f"{validation_region.metric_label}_blocktail{tail_percent}pct"
        spatial_tail_label = f"{validation_region.metric_label}_spatialtail{tail_percent}pct"
        spatial_tail_positions: dict[str, list[int]] = {}

        def _add_error_summaries(
            summaries: dict[str, dict[str, float | int]],
            *,
            point_label: str,
            error: torch.Tensor,  # [B,T,3,H,W]
        ) -> None:
            block_error = _block_mse(error)  # [B,T,Hp,Wp]
            spatial_error = block_error.mean(dim=(0, 1))  # [Hp,Wp]
            spatial_tail_count = max(1, math.ceil(validation_region.tail_fraction * spatial_error.numel()))
            spatial_tail_positions[point_label] = (
                spatial_error.flatten().topk(spatial_tail_count, largest=True).indices.cpu().tolist()
            )
            summaries[f"__latent_denoising_{point_label}_field_{global_label}_mse"] = _summary(error)
            summaries[f"__latent_denoising_{point_label}_field_{block_tail_label}_mse"] = _tail_summary(
                block_error,
                largest=True,
            )
            summaries[f"__latent_denoising_{point_label}_field_{global_label}_blockmax_mse"] = _maximum_summary(
                block_error
            )
            summaries[f"__latent_denoising_{point_label}_field_{spatial_tail_label}_mse"] = _tail_summary(
                spatial_error,
                largest=True,
            )

        target_float = target.float().clamp(-1.0, 1.0)  # [...,3,H,W]
        clean_float = clean_reconstruction.float().clamp(-1.0, 1.0)  # [...,3,H,W]
        if target_float.ndim != 5 or target_float.shape != clean_float.shape:
            raise ValueError("Latent-denoising targets and clean reconstructions must have identical shapes.")
        clean_error = (clean_float - target_float).square()  # [...,3,H,W]
        summaries: dict[str, dict[str, float | int]] = {}
        _add_error_summaries(summaries, point_label="clean", error=clean_error)
        configured_labels = {
            self._format_corruption_level(level)
            for level in self.pipeline.config.latent_denoising.validation.corruption_levels
        }
        metric_labels = self._latent_denoising_validation_metric_labels()
        if not set(metric_labels) <= set(noisy_reconstructions) or not set(noisy_reconstructions) <= configured_labels:
            raise ValueError("Latent-denoising validation reconstructions do not match configured corruption levels.")
        for point_label in metric_labels:
            point_reconstruction = noisy_reconstructions[point_label]  # [1,t,3,H,W]
            point_float = point_reconstruction.float().clamp(-1.0, 1.0)  # [...,3,H,W]
            if target_float.shape != point_float.shape:
                raise ValueError("Latent-denoising targets and noisy reconstructions must have identical shapes.")
            point_error = (point_float - target_float).square()  # [...,3,H,W]
            sensitivity_error = (point_float - clean_float).square()  # [...,3,H,W]
            _add_error_summaries(summaries, point_label=point_label, error=point_error)
            _add_error_summaries(
                summaries,
                point_label=f"{point_label}_sensitivity",
                error=sensitivity_error,
            )
        return summaries, spatial_tail_positions

    def _compute_latent_denoising_validation_latent_summaries(
        self,
        moments: Any,
        validation_region: _LatentDenoisingValidationRegion,
    ) -> tuple[dict[str, dict[str, float | int]], list[int]]:
        """Return whole-grid latent low-signal and posterior-sensitivity summaries."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        if moments.coords.ndim != 2 or int(moments.coords.shape[1]) not in {4, 5}:
            raise ValueError(
                "Latent-denoising full-field validation requires video coordinates [N,4|5], got "
                f"{tuple(moments.coords.shape)}."
            )
        posterior = DiagonalGaussianDistribution(moments)
        signal = posterior.mode().float().norm(dim=-1)  # [N]
        posterior_noise = posterior.std.float().norm(dim=-1)  # [N]
        coordinates = moments.coords.long()  # [N,4|5]
        grid_height = validation_region.image_height // validation_region.spatial_block_size
        grid_width = validation_region.image_width // validation_region.spatial_block_size
        spatial_rows = coordinates[:, 2]  # [N]
        spatial_columns = coordinates[:, 3]  # [N]
        invalid_spatial_coordinates = (  # [N]
            (spatial_rows < 0) | (spatial_rows >= grid_height) | (spatial_columns < 0) | (spatial_columns >= grid_width)
        )
        if bool(invalid_spatial_coordinates.any().item()):
            raise ValueError("Latent-denoising validation coordinates lie outside the configured full-field grid.")
        spatial_indices = spatial_rows * grid_width + spatial_columns  # [N]
        spatial_signal_sum = torch.zeros(  # [Hp*Wp]
            grid_height * grid_width,
            device=signal.device,
            dtype=torch.float32,
        )
        spatial_posterior_sum = torch.zeros_like(spatial_signal_sum)  # [Hp*Wp]
        spatial_count = torch.zeros_like(spatial_signal_sum)  # [Hp*Wp]
        spatial_signal_sum.index_add_(0, spatial_indices, signal)  # [Hp*Wp]
        spatial_posterior_sum.index_add_(0, spatial_indices, posterior_noise)  # [Hp*Wp]
        spatial_count.index_add_(0, spatial_indices, torch.ones_like(signal))  # [Hp*Wp]
        if bool((spatial_count == 0).any().item()):
            raise ValueError("Latent-denoising validation did not cover every configured spatial position.")
        spatial_signal = spatial_signal_sum / spatial_count  # [Hp*Wp]
        spatial_posterior = spatial_posterior_sum / spatial_count  # [Hp*Wp]
        spatial_median_signal = spatial_signal.median()  # []
        posterior_to_signal = spatial_posterior / spatial_signal.clamp_min(1e-12)  # [Hp*Wp]
        tail_count = max(1, math.ceil(validation_region.tail_fraction * spatial_signal.numel()))
        low_signal_selection = spatial_signal.topk(tail_count, largest=False)
        low_signal = low_signal_selection.values  # [K]
        high_posterior_ratio = posterior_to_signal.topk(tail_count, largest=True).values  # [K]

        def _scalar_summary(value: torch.Tensor) -> dict[str, float | int]:  # value: []
            return {"sum": float(value.item()), "count": 1}

        label = validation_region.metric_label
        summaries = {
            f"__latent_denoising_latent_{label}_signal_lowtail_to_median_ratio": _scalar_summary(
                low_signal.mean() / spatial_median_signal.clamp_min(1e-12)
            ),
            f"__latent_denoising_latent_{label}_signal_min_to_median_ratio": _scalar_summary(
                spatial_signal.min() / spatial_median_signal.clamp_min(1e-12)
            ),
            f"__latent_denoising_latent_{label}_posterior_to_signal_tail_ratio": _scalar_summary(
                high_posterior_ratio.mean()
            ),
        }
        return summaries, low_signal_selection.indices.cpu().tolist()

    def _resolve_step_task_types(self, data_batch: dict[str, torch.Tensor], default: str) -> tuple[str, str]:
        """Resolve logical and runtime task types from one batch."""
        task_type = self.pipeline._normalize_task_type(data_batch.get(TASK_TYPE_KEY, default), default=default)
        runtime_task_type = self.pipeline._normalize_task_type(
            data_batch.get(RESOLVED_TASK_TYPE_KEY, task_type),
            default=task_type,
        )
        return task_type, runtime_task_type

    def _build_sparse_step_inputs(
        self,
        data_batch: dict[str, torch.Tensor],
        *,
        default_task_type: str,
        clone_input: bool,
    ) -> _SparseStepInputs:
        """Build the shared sparse input prelude for model step methods."""
        if FEATS_KEY not in data_batch or COORDS_KEY not in data_batch:
            raise KeyError("TokenizerModel step requires sparse `feats` and `coords` inputs.")

        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        # Activation cast, not a parameter cast: feeding the network reduced-precision
        # feats is what keeps activation memory flat now that the weights are FP32.
        dtype = self.pipeline._get_compute_dtype()
        task_type, runtime_task_type = self._resolve_step_task_types(data_batch, default=default_task_type)
        feats = data_batch[FEATS_KEY].to(dtype=dtype)  # [N,C]
        coords = data_batch[COORDS_KEY].int()  # [N,D]
        x = SparseTensor(feats=feats, coords=coords)  # [N,C], [N,D]
        x_input = x.replace(feats=feats.clone()) if clone_input else None  # [N,C] | None
        return _SparseStepInputs(
            feats=feats,
            coords=coords,
            x=x,
            x_input=x_input,
            task_type=task_type,
            runtime_task_type=runtime_task_type,
            dtype=dtype,
        )

    def _get_validation_metric(self) -> Any:
        """Return the metric module used for validation reconstruction metrics.

        Training configs may disable ``config.metric`` to avoid carrying a metric
        module during train steps. Online validation still needs PSNR/SSIM
        aggregation, so we lazily create a tokenizer metric the first time a
        reconstruction validation task runs. Expensive perceptual metrics remain
        opt-in through ``config.eval_lpips``.
        """
        if self.pipeline.metric is not None:
            return self.pipeline.metric

        if self.pipeline.validation_metric is None:
            from cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics import (
                TokenizerMetric,
            )

            validation_metric = TokenizerMetric(
                compute_psnr=True,
                compute_ssim=True,
                compute_lpips=self.pipeline.config.eval_lpips,
                compute_code_usage=False,
            )
            # This validation-only module is created after distributed wrapping
            # and must not add its frozen LPIPS backbone to training checkpoints.
            object.__setattr__(self.pipeline, "validation_metric", validation_metric)

        return self.pipeline.validation_metric

    @staticmethod
    def _is_tokenbench_task(task_type: str) -> bool:
        """Return whether a validation task uses TokenBench semantics."""
        from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import is_tokenbench_task

        return is_tokenbench_task(task_type)

    @staticmethod
    def _get_batch_int(data_batch: dict[str, Any], key: str, default: int = 0) -> int:
        """Return one integer-like value from a validation batch."""
        value = data_batch.get(key, default)
        if isinstance(value, torch.Tensor):
            return int(value.item())
        return int(value)

    @staticmethod
    def _get_batch_bool(data_batch: dict[str, Any], key: str, default: bool = False) -> bool:
        """Return one boolean-like value from a validation batch."""
        value = data_batch.get(key, default)
        if isinstance(value, torch.Tensor):
            return bool(value.item())
        return bool(value)

    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None:
        """Called at the start of training. Init EMA and per-path training state.

        The network is deliberately *not* cast to ``config.precision`` here: parameters
        stay FP32 and act as their own master copy, with reduced-precision compute coming
        from the autocast context around each step (:meth:`_compute_autocast`). This is
        what lets Muon/DION2 accumulate updates in FP32 without a second master copy, and
        it means a bf16 checkpoint loaded later is upcast into the FP32 parameters.
        """
        if self.pipeline.loss_fn is not None and getattr(
            self.pipeline.loss_fn,
            "prefetch_distributed_normalizers_with_gloo",
            False,
        ):
            normalizer_timeout_seconds = self.pipeline.config.distributed_normalizer_process_group_timeout_seconds
            if (
                isinstance(normalizer_timeout_seconds, bool)
                or not isinstance(normalizer_timeout_seconds, int)
                or normalizer_timeout_seconds <= 0
            ):
                raise ValueError(
                    "distributed_normalizer_process_group_timeout_seconds must be a positive integer, "
                    f"got {normalizer_timeout_seconds!r}."
                )
            process_group = (
                dist.new_group(
                    backend="gloo",
                    timeout=timedelta(seconds=normalizer_timeout_seconds),
                )
                if dist.is_initialized()
                else None
            )
            self.pipeline.loss_fn.set_distributed_normalizer_process_group(process_group)
            logging.info("Enabled CPU/Gloo prefetch for distributed loss normalizers")
        elif self.pipeline.loss_fn is not None and getattr(
            self.pipeline.loss_fn,
            "prefetch_distributed_normalizers_with_nccl",
            False,
        ):
            logging.info("Enabled dedicated-stream NCCL prefetch for distributed loss normalizers")

        # Freeze continuous path if configured (for Stage 2 dual decoder training)
        if self.pipeline.config.freeze_continuous_path and self.pipeline.network is not None:
            self._freeze_continuous_path()
        if self.pipeline.config.decoder_only_finetune:
            self._freeze_for_decoder_only_finetune()

        self._prepare_rq_quantizer_for_training()

        # Initialize EMA tracker after model is on correct device/dtype
        # EMA must be in FP32 for numerical stability
        if self.pipeline.config.ema.enabled:
            # Cast immediately so an FP32 checkpoint is never copied through a
            # reduced-precision destination before the EMA callback runs.
            self.pipeline.ema = TokenizerEMAModelTracker(
                self.pipeline,
                beta=self.pipeline.config.ema.beta,
                parameter_filter=self._include_parameter_in_ema,
            ).to(dtype=torch.float32)
            # EMA weights are stored as FP32 buffers inside TokenizerEMAModelTracker
            logging.info(f"EMA initialized with beta={self.pipeline.config.ema.beta}")

        logging.info(f"Model precision: {self.pipeline.config.precision}")
        logging.info(f"EMA enabled: {self.pipeline.config.ema.enabled}")
        logging.info(f"Freeze continuous path: {self.pipeline.config.freeze_continuous_path}")
        logging.info(f"Decoder-only finetune: {self.pipeline.config.decoder_only_finetune}")
        if self.pipeline.config.freeze_continuous_path:
            logging.info(
                "Using torch.no_grad() for frozen encoder and VAE decoder in forward pass "
                "(reduces memory and speeds up forward)"
            )
        # Note: Gradient clipping is handled by GradientClippingCallback in on_before_optimizer_step
        # This ensures correct behavior with gradient accumulation
        logging.info(f"Gradient clipping config: max_grad_norm={self.pipeline.config.max_grad_norm}")
        self.pipeline._set_frozen_perceptual_modules_eval()

    @staticmethod
    def _include_parameter_in_ema(name: str, parameter: nn.Parameter) -> bool:
        """Keep adversarial heads out of the reconstruction model EMA."""
        del parameter
        return not name.startswith("video_adversary.")

    def _prepare_rq_quantizer_for_training(self) -> None:
        """Keep residual-VQ codebook state in FP32 and outside gradient updates."""
        if self.pipeline.network is None:
            return
        quantizer = getattr(self.pipeline.network, "quantizer", None)
        if not isinstance(quantizer, RQBottleneck):
            return

        # RQ updates codebook weights and EMA statistics directly. Keep their
        # accumulation precision stable and undo path-freezing requires-grad changes.
        quantizer.to(dtype=torch.float32)
        for codebook in quantizer.codebooks:
            codebook.weight.requires_grad_(False)  # [K+1,E]

    def _network_uses_rq_quantizer(self) -> bool:
        """Return whether training uses residual quantization commitment loss."""
        if self.pipeline.network is None:
            return False
        network_cfg = getattr(self.pipeline.network, "config", None)
        use_quantizer = getattr(network_cfg, "use_quantizer", None)
        quantizer_type = getattr(network_cfg, "quantizer_type", None)
        if use_quantizer is None:
            use_quantizer = getattr(self.pipeline.network, "use_quantizer", False)
        if quantizer_type is None:
            quantizer_type = getattr(self.pipeline.network, "quantizer_type", None)
        return bool(use_quantizer and quantizer_type == "rq")

    def _freeze_continuous_path(self) -> None:
        """Freeze the continuous VAE path components.

        Freezes encoder, proj, decoder, and related alignment modules.
        Only discrete_decoder and trainable quantizer parameters remain trainable
        for Stage 1.5/2. Residual-VQ codebooks remain EMA-updated.

        Note: In addition to setting requires_grad=False here, training_step()
        also uses torch.no_grad() context for frozen components to avoid building
        computation graphs, which significantly reduces forward pass time and memory.
        """
        frozen_count = 0
        trainable_count = 0

        # Components to freeze (continuous VAE path)
        freeze_prefixes = [
            "encoder",
            "proj",
            "decoder",  # continuous decoder
            "teacher_encoder",
            "text_encoder",
            "logit_scale",
            "logit_bias",
            "teacher_logit_scale",
            "teacher_logit_bias",
            "post_logit_scale",
            "post_logit_bias",
            "post_alignment_proj",
            "post_alignment_head",
        ]

        # If unfreeze_continuous_decoder, remove "decoder" from freeze list
        # (discrete_decoder is handled separately by trainable_prefixes)
        if self.pipeline.config.unfreeze_continuous_decoder:
            freeze_prefixes = [p for p in freeze_prefixes if p != "decoder"]

        # Components to keep trainable (discrete path)
        trainable_prefixes = [
            "discrete_decoder",
            "quantizer",
        ]

        unfrozen_decoder_count = 0
        for name, param in self.pipeline.network.named_parameters():
            # Check if should be trainable (discrete path)
            is_trainable = any(name.startswith(prefix) for prefix in trainable_prefixes)

            if is_trainable:
                param.requires_grad = True
                trainable_count += param.numel()
            else:
                # Check if should be frozen (continuous path)
                should_freeze = any(name.startswith(prefix) for prefix in freeze_prefixes)
                if should_freeze:
                    param.requires_grad = False
                    frozen_count += param.numel()
                else:
                    # Continuous decoder (when unfreeze_continuous_decoder=True) or unknown param
                    if self.pipeline.config.unfreeze_continuous_decoder and name.startswith("decoder"):
                        param.requires_grad = True
                        unfrozen_decoder_count += param.numel()
                        trainable_count += param.numel()
                    else:
                        logging.warning(f"Unknown parameter during freeze: {name}, keeping trainable")
                        trainable_count += param.numel()

        msg = f"Freeze continuous path: frozen {frozen_count:,} params, trainable {trainable_count:,} params"
        if unfrozen_decoder_count > 0:
            msg += f" (incl. {unfrozen_decoder_count:,} continuous decoder params with low LR)"
        logging.info(msg)

    def _freeze_for_decoder_only_finetune(self) -> None:
        """Hard-isolate decoder and discriminator updates from semantic modules."""
        if self.pipeline.network is None:
            raise ValueError("Decoder-only finetuning requires a tokenizer network.")
        if self.pipeline.config.freeze_continuous_path:
            raise ValueError("decoder_only_finetune cannot be combined with freeze_continuous_path.")

        frozen_count = 0
        decoder_count = 0
        for name, parameter in self.pipeline.network.named_parameters():
            trainable = name.startswith("decoder.") and not name.startswith("discrete_decoder.")
            parameter.requires_grad_(trainable)
            if trainable:
                decoder_count += parameter.numel()
            else:
                frozen_count += parameter.numel()

        if decoder_count == 0:
            raise RuntimeError("Decoder-only finetuning found no continuous-decoder parameters.")
        if self.pipeline.loss_fn is not None:
            # Reconstruction losses contain device sentinels and frozen feature
            # extractors; none of them belongs to the decoder adaptation target.
            self.pipeline.loss_fn.requires_grad_(False)
        if self.pipeline.video_adversary is not None:
            self.pipeline.video_adversary.discriminator.backbone.requires_grad_(False)
            self.pipeline.video_adversary.discriminator.heads.requires_grad_(True)
        logging.info(
            f"Decoder-only finetune: froze {frozen_count:,} tokenizer params and enabled "
            f"{decoder_count:,} continuous-decoder params."
        )

    def on_after_backward(self, iteration: int = 0) -> None:
        """Hook called after backward pass.

        Note: Gradient clipping is NOT done here because this is called per-backward,
        not per-optimizer-step. With gradient accumulation (grad_accum_iter > 1),
        clipping here would incorrectly clip intermediate accumulated gradients.

        Instead, gradient clipping is handled by GradientClippingCallback which
        runs in on_before_optimizer_step (once per optimizer step, after all
        accumulation is complete).

        Args:
            iteration: Current training iteration (unused, for API compatibility).
        """
        # Gradient clipping is handled by GradientClippingCallback
        pass

    def init_optimizer_scheduler(
        self,
        optimizer_config: LazyDict,
        scheduler_config: LazyDict,
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """Create optimizer and scheduler with encoder LR multiplier.

        Supports automatic LR scaling for multi-node training:
        - If `base_lr` is set: lr = base_lr * world_size (linear scaling)
        - If only `lr` is set: uses lr directly (no scaling)

        Args:
            optimizer_config: Optimizer configuration with lr, weight_decay, etc.
                - lr: Learning rate (used directly if base_lr not set)
                - base_lr: Base learning rate to scale by world_size
                - lr_scale_mode: "linear" (default) or "sqrt"
                - encoder_lr_multiplier: LR multiplier for encoder (default 0.1)
                - latent_proj_lr_multiplier: LR multiplier for encoder-to-latent projection.
            scheduler_config: Scheduler configuration with warmup_steps, end_lr, etc.

        Returns:
            Tuple of (optimizer, scheduler).
        """
        import torch.distributed as dist

        # Get world size for LR scaling
        if dist.is_initialized():
            world_size = dist.get_world_size()
        else:
            world_size = 1

        # Extract optimizer params
        explicit_lr = optimizer_config.get("lr", 3e-4)
        base_lr_config = optimizer_config.get("base_lr", None)
        lr_scale_mode = optimizer_config.get("lr_scale_mode", "linear")
        encoder_lr_multiplier = optimizer_config.get("encoder_lr_multiplier", 0.1)
        latent_proj_lr_multiplier = optimizer_config.get("latent_proj_lr_multiplier", 1.0)
        decoder_lr_multiplier = optimizer_config.get("decoder_lr_multiplier", 1.0)
        text_decoder_lr_multiplier = optimizer_config.get("text_decoder_lr_multiplier", 1.0)
        weight_decay = optimizer_config.get("weight_decay", 0.1)
        betas_config = optimizer_config.get("betas", (0.9, 0.95))
        try:
            beta1, beta2 = betas_config
        except (TypeError, ValueError) as error:
            raise ValueError(f"Optimizer betas must contain exactly two values, got {betas_config!r}.") from error
        # Hydra materializes tuple configs as ListConfig, which async DCP cannot stage.
        betas = (float(beta1), float(beta2))
        eps = optimizer_config.get("eps", 1e-8)

        # Compute effective learning rate
        if base_lr_config is not None:
            # Scale base_lr by world_size
            if lr_scale_mode == "linear":
                base_lr = base_lr_config * world_size
            elif lr_scale_mode == "sqrt":
                import math

                base_lr = base_lr_config * math.sqrt(world_size)
            else:
                raise ValueError(f"Unknown lr_scale_mode: {lr_scale_mode}. Use 'linear' or 'sqrt'.")
            logging.info(
                f"LR scaling ({lr_scale_mode}): base_lr={base_lr_config:.2e} * world_size={world_size} = {base_lr:.2e}"
            )
        else:
            # Use explicit lr
            base_lr = explicit_lr
            if world_size > 1:
                logging.info(
                    f"Using explicit lr={base_lr:.2e} (no auto-scaling). "
                    f"Consider using 'base_lr' for automatic scaling with world_size={world_size}."
                )

        # Create parameter groups with per-component LR multipliers
        param_groups = create_param_groups(
            model=self.pipeline,
            base_lr=base_lr,
            encoder_lr_multiplier=encoder_lr_multiplier,
            latent_proj_lr_multiplier=latent_proj_lr_multiplier,
            decoder_lr_multiplier=decoder_lr_multiplier,
            text_decoder_lr_multiplier=text_decoder_lr_multiplier,
            weight_decay=weight_decay,
            adversarial_discriminator_lr=(
                self.pipeline.config.video_adversarial.discriminator_lr
                if self.pipeline.config.video_adversarial.enabled
                else None
            ),
            adversarial_discriminator_betas=(
                self.pipeline.config.video_adversarial.discriminator_betas
                if self.pipeline.config.video_adversarial.enabled
                else None
            ),
            adversarial_discriminator_weight_decay=self.pipeline.config.video_adversarial.discriminator_weight_decay,
        )

        # Log parameter counts
        for group in param_groups:
            num_params = sum(p.numel() for p in group["params"])
            logging.info(
                f"Param group '{group['name']}': {num_params:,} params, "
                f"lr={group['lr']:.2e}, wd={group['weight_decay']}"
            )

        # Create optimizer based on type
        optimizer_type = optimizer_config.get("type", "FusedAdam")
        if self.pipeline.config.video_adversarial.enabled and optimizer_type != "AdamW":
            raise ValueError("VideoMAE adversarial tuning requires type='AdamW' for independent head betas.")

        if optimizer_type == "FusedAdam":
            if not HAS_FUSED_ADAM:
                raise ImportError(
                    "FusedAdam requested but not available. Please install transformer_engine or use type='AdamW'."
                )
            optimizer = FusedAdam(
                param_groups,
                lr=base_lr,
                betas=betas,
                eps=eps,
                adam_w_mode=True,  # Decoupled weight decay like AdamW
            )
            logging.info("Using FusedAdam optimizer (fused CUDA kernels)")
        elif optimizer_type == "AdamW":
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=base_lr,
                betas=betas,
                eps=eps,
            )
            logging.info("Using AdamW optimizer")
        elif optimizer_type == "MuonWithAuxAdamW":
            if MuonWithAuxAdamW is None:
                raise ImportError(
                    "MuonWithAuxAdamW requested but unavailable. Please install transformer_engine or use "
                    "type='FusedAdam'."
                )
            optimizer = MuonWithAuxAdamW(
                param_groups,
                lr=base_lr,
                muon_momentum=optimizer_config.get("muon_momentum", 0.95),
                muon_lr_scale=optimizer_config.get("muon_lr_scale", 0.2),
                ns_steps=optimizer_config.get("ns_steps", 5),
                nesterov=optimizer_config.get("nesterov", True),
                weight_decay=weight_decay,
                adam_betas=betas,
                eps=eps,
                use_distributed=optimizer_config.get("use_distributed", True),
                capturable=optimizer_config.get("capturable", False),
                # No master weights: the parameters are FP32 and are their own master copy,
                # so a second FP32 copy would be a bit-identical duplicate per parameter.
                orthogonalize_skip_patterns=tuple(optimizer_config.get("orthogonalize_skip_patterns", ())),
            )
            optimizer.categorize_params(self.pipeline)
            logging.info("Using Muon optimizer with auxiliary fused AdamW")
        elif optimizer_type == "BatchedMuonWithAuxAdamW":
            if BatchedMuonWithAuxAdamW is None:
                raise ImportError(
                    "BatchedMuonWithAuxAdamW requested but unavailable. Please install transformer_engine or use "
                    "type='FusedAdam'."
                )
            optimizer = BatchedMuonWithAuxAdamW(
                param_groups,
                lr=base_lr,
                muon_momentum=optimizer_config.get("muon_momentum", 0.95),
                muon_lr_scale=optimizer_config.get("muon_lr_scale", 0.2),
                ns_steps=optimizer_config.get("ns_steps", 5),
                nesterov=optimizer_config.get("nesterov", True),
                weight_decay=weight_decay,
                adam_betas=betas,
                eps=eps,
                use_distributed=optimizer_config.get("use_distributed", True),
                capturable=optimizer_config.get("capturable", False),
                # See the MuonWithAuxAdamW branch: FP32 parameters need no master copy, and
                # leaving master weights off is also what keeps dense shape-batching eligible.
                orthogonalize_skip_patterns=tuple(optimizer_config.get("orthogonalize_skip_patterns", ())),
                max_dense_muon_ns_matrices=optimizer_config.get("max_dense_muon_ns_matrices", 8),
            )
            optimizer.categorize_params(self.pipeline)
            logging.info("Using shape-batched Muon optimizer with auxiliary fused AdamW")
        elif optimizer_type == "Dion2WithAuxAdamW":
            if Dion2WithAuxAdamW is None:
                raise ImportError(
                    "Dion2WithAuxAdamW requested but unavailable. Please install transformer_engine or use "
                    "type='FusedAdam'."
                )
            optimizer = Dion2WithAuxAdamW(
                param_groups,
                lr=base_lr,
                muon_momentum=optimizer_config.get("muon_momentum", 0.95),
                muon_lr_scale=optimizer_config.get("muon_lr_scale", 0.2),
                ns_steps=optimizer_config.get("ns_steps", 5),
                nesterov=optimizer_config.get("nesterov", True),
                fraction=optimizer_config.get("fraction", 1.0),
                ef_decay=optimizer_config.get("ef_decay", 0.95),
                weight_decay=weight_decay,
                adam_betas=betas,
                eps=eps,
                use_distributed=optimizer_config.get("use_distributed", True),
                capturable=optimizer_config.get("capturable", True),
                # Dion2's auxiliary AdamW update uses the capturable kernel, while FP32
                # parameters remain their own master copy.
                orthogonalize_skip_patterns=tuple(optimizer_config.get("orthogonalize_skip_patterns", ())),
                max_dion2_megabatch_width=optimizer_config.get("max_dion2_megabatch_width", 25),
                dion2_profile_phases=optimizer_config.get("dion2_profile_phases", False),
            )
            optimizer.categorize_params(self.pipeline)
            logging.info("Using Dion2 optimizer with auxiliary fused AdamW")
        else:
            raise ValueError(
                f"Unknown optimizer type: {optimizer_type}. Use 'FusedAdam', 'AdamW', 'MuonWithAuxAdamW', "
                "'BatchedMuonWithAuxAdamW', or 'Dion2WithAuxAdamW'."
            )

        # Extract scheduler params
        warmup_steps = scheduler_config.get("warmup_steps", 2000)
        total_steps = scheduler_config.get("total_steps", 200000)
        end_lr = scheduler_config.get("end_lr", 3e-5)

        # Create scheduler
        scheduler = CosineWithEndLR(
            optimizer=optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            end_lr=end_lr,
        )

        return optimizer, scheduler

    def prepare_training_batch_distributed_normalizers(
        self,
        data_batch: dict[str, Any],
        *,
        target_device: torch.device,
    ) -> dict[str, Any]:
        """Launch exact CPU normalizers before an accumulation window runs."""
        if self.pipeline.loss_fn is None or not getattr(
            self.pipeline.loss_fn,
            "prefetch_distributed_normalizers_across_accumulation",
            False,
        ):
            return {}

        task_type, _runtime_task_type = self._resolve_step_task_types(data_batch, default="image_rec")
        normalizers: dict[str, Any] = {}
        text_targets = data_batch.get(TEXT_TARGETS_KEY)  # [B,S] | None
        if (
            text_targets is not None
            and task_type_is(task_type, TaskFamily.IMAGE_CAPTION, TaskFamily.IMAGE_VQA)
            and hasattr(self.pipeline.loss_fn, "prepare_itg_distributed_normalizer")
        ):
            normalizer = self.pipeline.loss_fn.prepare_itg_distributed_normalizer(
                text_targets,
                data_batch.get("segment_ids"),
                target_device=target_device,
            )
            if normalizer is not None:
                normalizers["itg"] = normalizer

        if (
            (not self.pipeline.config.freeze_continuous_path or self.pipeline.config.decoder_only_finetune)
            and task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION, TaskFamily.VIDEO_RECONSTRUCTION)
            and hasattr(self.pipeline.loss_fn, "prepare_reconstruction_distributed_normalizer")
        ):
            input_features = data_batch[FEATS_KEY]  # [N,C]
            input_coords = data_batch[COORDS_KEY]  # [N,D]
            if input_coords.ndim != 2 or input_coords.shape[0] == 0:
                raise ValueError(
                    f"Reconstruction normalizer prefetch requires non-empty [N,D] coordinates, "
                    f"got {tuple(input_coords.shape)}."
                )
            num_reconstruction_samples = int(input_coords[:, 0].max().item()) + 1
            normalizer = self.pipeline.loss_fn.prepare_reconstruction_distributed_normalizer(
                input_features=input_features,
                input_coords=input_coords,
                num_reconstruction_samples=num_reconstruction_samples,
                target_device=target_device,
            )
            if normalizer is not None:
                normalizers["reconstruction"] = normalizer

        return normalizers

    def training_step(
        self,
        data_batch: dict[str, Any],
        iteration: int,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Execute a single training step under the compute-precision autocast.

        The step body is :meth:`_training_step_impl`; this wrapper exists only to install
        the autocast context around it, so the network and every loss it feeds compute in
        ``config.precision`` while reading FP32 parameters. Backward runs outside the
        context, which is the documented autocast usage, and the gradients it produces are
        FP32 to match the parameters.

        Args:
            data_batch: Input batch with feats, coords, and optional metadata.
            iteration: Current training iteration.

        Returns:
            Tuple of (output_batch dict, total_loss tensor).
        """
        with self.pipeline._compute_autocast():
            return self._training_step_impl(data_batch, iteration)

    def _training_step_impl(
        self,
        data_batch: dict[str, Any],
        iteration: int,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Run one training step. Called by :meth:`training_step` under autocast.

        Args:
            data_batch: Input batch with feats, coords, and optional metadata.
            iteration: Current training iteration.

        Returns:
            Tuple of (output_batch dict, total_loss tensor).
        """
        step_inputs = self._build_sparse_step_inputs(
            data_batch,
            default_task_type="image_rec",
            clone_input=True,
        )
        feats = step_inputs.feats
        task_type = step_inputs.task_type
        runtime_task_type = step_inputs.runtime_task_type
        x = step_inputs.x
        x_input = step_inputs.x_input
        device = feats.device

        prefetched_normalizers = data_batch.pop(PREFETCHED_DISTRIBUTED_NORMALIZERS_KEY, {})

        # Prepare text inputs if available
        text_inputs = data_batch.get(TEXT_INPUTS_KEY)
        text_targets_batch = data_batch.get(TEXT_TARGETS_KEY)
        text_segment_ids = data_batch.get("segment_ids")
        text_feat = None
        itg_distributed_normalizer = prefetched_normalizers.get("itg")
        reconstruction_distributed_normalizer = prefetched_normalizers.get("reconstruction")
        commitment_distributed_normalizer = prefetched_normalizers.get("commitment")
        if (
            itg_distributed_normalizer is None
            and text_targets_batch is not None
            and task_type_is(task_type, TaskFamily.IMAGE_CAPTION, TaskFamily.IMAGE_VQA)
            and hasattr(self.pipeline.loss_fn, "prepare_itg_distributed_normalizer")
        ):
            itg_distributed_normalizer = self.pipeline.loss_fn.prepare_itg_distributed_normalizer(
                text_targets_batch,
                text_segment_ids,
            )

        # Check if we should use no_grad for frozen continuous path (S1.5/S2 mode)
        # This avoids building computation graphs for frozen encoder and VAE decoder,
        # significantly reducing forward pass time and memory usage.
        # Safe because: encoder is frozen, quantizer uses EMA (no gradients needed),
        # and only discrete_decoder needs gradients.
        use_no_grad_for_frozen = (
            self.pipeline.config.freeze_continuous_path or self.pipeline.config.decoder_only_finetune
        )
        # When unfreeze_continuous_decoder=True, the encoder is still frozen (no_grad)
        # but the continuous decoder needs gradients, so don't wrap it in no_grad.
        use_no_grad_for_vae_decoder = (
            self.pipeline.config.freeze_continuous_path
            and not self.pipeline.config.unfreeze_continuous_decoder
            and not self.pipeline.config.decoder_only_finetune
        )
        if (
            reconstruction_distributed_normalizer is None
            and (not use_no_grad_for_frozen or self.pipeline.config.decoder_only_finetune)
            and task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION, TaskFamily.VIDEO_RECONSTRUCTION)
            and hasattr(self.pipeline.loss_fn, "prepare_reconstruction_distributed_normalizer")
        ):
            reconstruction_distributed_normalizer = self.pipeline.loss_fn.prepare_reconstruction_distributed_normalizer(
                input_features=x.feats,
                input_coords=x.coords,
                num_reconstruction_samples=int(x.shape[0]),
            )
        # Determine if this is a text alignment task (image_text)
        # Only these tasks need image_feat and post_image_feat for ITD/ITC losses
        # Reconstruction tasks (image_rec, video_rec) don't use these features
        is_text_alignment_task = task_type_is(task_type, TaskFamily.IMAGE_TEXT)

        # Encode text if needed (text encoder is always frozen)
        teacher_image_feat = None
        if (
            hasattr(self.pipeline.network, "use_text_alignment")
            and self.pipeline.network.use_text_alignment
            and text_inputs is not None
            and is_text_alignment_task
        ):
            with torch.no_grad():
                text_feat = self.pipeline.network.encode_text(text_inputs.int(), normalize=True)

                # Get teacher image features for ITD loss
                # Teacher encoder is frozen and provides distillation target
                if task_type_is(task_type, TaskFamily.IMAGE_TEXT) and hasattr(self.pipeline.network, "teacher_encoder"):
                    _, teacher_image_feat, _ = self.pipeline.network.teacher_encoder(x)
                    teacher_image_feat = F.normalize(teacher_image_feat, dim=-1)

        with (
            self.pipeline._override_network_temporal_batch_sizes_for_task(runtime_task_type, iteration=iteration),
            self.pipeline._override_network_decode_runtime_for_task(runtime_task_type) as use_task_decode_runtime,
        ):
            text_logits = None
            text_hidden_states = None
            text_output_projection = None
            text_targets = None
            num_pooled = None
            post_image_feat = None
            vae_rec_list_for_vis = None
            commitment_token_count = None
            latent_denoising_stats: dict[str, torch.Tensor] | None = None

            # Encode - use no_grad when continuous path is frozen (S1.5/S2).
            # Only compute image_feat for text-alignment tasks. For caption/vqa/rec
            # tasks in S3 (no ITC/ITD), this avoids unnecessary encoder.head compute.
            # Guard: if all samples are text-only (no image patches), skip encoder.
            compute_image_feat = is_text_alignment_task
            has_patches = x.feats.numel() > 0
            if has_patches:
                if use_no_grad_for_frozen:
                    with torch.no_grad():
                        z, image_feat, x_no_proj = self.pipeline.network.encode(
                            x, normalize=True, compute_image_feat=compute_image_feat
                        )
                else:
                    z, image_feat, x_no_proj = self.pipeline.network.encode(
                        x, normalize=True, compute_image_feat=compute_image_feat
                    )
            else:
                # All text-only batch — skip encoder, create empty outputs
                from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
                    SparseTensor as _SparseTensor,
                )

                _device = next(self.pipeline.network.parameters()).device
                # Activation dtype, which the FP32 parameters no longer carry: these
                # empty features stand in for encoder outputs and have to match the
                # dtype the autocast'd network would have produced.
                _dtype = self.pipeline._get_compute_dtype()
                _enc_dim = getattr(self.pipeline.network, "latent_channels", 32) * 2
                z = _SparseTensor(
                    feats=torch.empty(0, _enc_dim, device=_device, dtype=_dtype),
                    coords=x.coords,
                )
                image_feat = None
                x_no_proj = _SparseTensor(
                    feats=torch.empty(0, self.pipeline.network.encoder.model_channels, device=_device, dtype=_dtype),
                    coords=x.coords,
                )

            # Compute post alignment features.
            if (
                hasattr(self.pipeline.network, "use_post_text_alignment")
                and self.pipeline.network.use_post_text_alignment
            ):
                if hasattr(self.pipeline.network, "post_alignment_proj") and hasattr(
                    self.pipeline.network, "post_alignment_head"
                ):
                    if use_no_grad_for_frozen:
                        if is_text_alignment_task:
                            with torch.no_grad():
                                latent_channels = getattr(self.pipeline.network, "latent_channels", 32)
                                post_x = self.pipeline.network.post_alignment_proj(
                                    z.replace(z.feats[:, :latent_channels])
                                )
                                post_image_feat = self.pipeline.network.post_alignment_head(post_x).feats
                                post_image_feat = F.normalize(post_image_feat, dim=-1)
                    else:
                        latent_channels = getattr(self.pipeline.network, "latent_channels", 32)
                        post_x = self.pipeline.network.post_alignment_proj(z.replace(z.feats[:, :latent_channels]))
                        post_image_feat = self.pipeline.network.post_alignment_head(post_x).feats
                        post_image_feat = F.normalize(post_image_feat, dim=-1)

            # Text decoder path (ITG - Image-to-Text Generation).
            if (
                getattr(self.pipeline.network, "use_text_decoder", False)
                and self.pipeline.network.text_decoder_wrapper is not None
                and task_type_is(task_type, TaskFamily.IMAGE_CAPTION, TaskFamily.IMAGE_VQA)
                and text_inputs is not None
            ):
                image_patch_indices = data_batch.get(IMAGE_PATCH_INDICES_KEY)
                if text_targets_batch is not None and image_patch_indices is not None:
                    use_chunked_text_projection = bool(
                        getattr(self.pipeline.loss_fn, "use_itg_loss", False)
                        and getattr(self.pipeline.loss_fn, "itg_loss_chunk_size", None) is not None
                    )
                    text_decoder_output, num_pooled = self.pipeline.network.decode_text(
                        input_ids=text_inputs.int(),
                        image_feats=x_no_proj,
                        image_patch_indices=image_patch_indices,
                        segment_ids=text_segment_ids,
                        return_hidden_states=use_chunked_text_projection,
                    )
                    if use_chunked_text_projection:
                        text_hidden_states = text_decoder_output  # [B,S,D]
                        text_output_projection = self.pipeline.network.text_decoder_wrapper.output_projection
                    else:
                        text_logits = text_decoder_output  # [B,S,Vocab]
                    text_targets = text_targets_batch

            # Decode if using decoder
            use_decoder = self.pipeline._network_uses_decoder()
            disentangle_itc_rec = getattr(self.pipeline.loss_fn, "disentangle_itc_rec", False)
            if disentangle_itc_rec and task_type_is(
                task_type,
                TaskFamily.IMAGE_TEXT,
                TaskFamily.IMAGE_CAPTION,
                TaskFamily.IMAGE_VQA,
            ):
                use_decoder = False

            crop_pos: list[tuple[int, int]] | None = None
            if use_decoder:
                from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
                    DiagonalGaussianDistribution,
                )

                if use_no_grad_for_frozen:
                    with torch.no_grad():
                        pos = DiagonalGaussianDistribution(z)
                        reconstruction_latent = self._select_reconstruction_latent(pos)  # [N,C]
                        if self.pipeline.config.latent_denoising.enabled and task_type_is(
                            task_type,
                            TaskFamily.IMAGE_RECONSTRUCTION,
                            TaskFamily.VIDEO_RECONSTRUCTION,
                        ):
                            latent_denoising_generator = self._build_latent_denoising_generator(
                                data_batch=data_batch,
                                iteration=iteration,
                                device=reconstruction_latent.device,
                            )
                            latent, latent_denoising_stats = self._prepare_latent_denoising_input(
                                clean_latent=reconstruction_latent,
                                latent_template=z,
                                generator=latent_denoising_generator,
                            )
                        else:
                            latent = z.replace(reconstruction_latent)
                else:
                    pos = DiagonalGaussianDistribution(z)
                    reconstruction_latent = self._select_reconstruction_latent(pos)  # [N,C]
                    if self.pipeline.config.latent_denoising.enabled and task_type_is(
                        task_type,
                        TaskFamily.IMAGE_RECONSTRUCTION,
                        TaskFamily.VIDEO_RECONSTRUCTION,
                    ):
                        latent_denoising_generator = self._build_latent_denoising_generator(
                            data_batch=data_batch,
                            iteration=iteration,
                            device=reconstruction_latent.device,
                        )
                        latent, latent_denoising_stats = self._prepare_latent_denoising_input(
                            clean_latent=reconstruction_latent,
                            latent_template=z,
                            generator=latent_denoising_generator,
                        )
                    else:
                        latent = z.replace(reconstruction_latent)

                commit_loss = None
                quantized = None
                quant_indices = None
                if getattr(self.pipeline.network, "use_quantizer", False):
                    quantizer = self.pipeline.network.quantizer
                    quantizer_dim = getattr(self.pipeline.network, "quantizer_feature_dim", 32)
                    quantizer_features = z.feats[:, :quantizer_dim]  # [N,Dq]
                    quantized, quant_indices, commit_loss = quantizer(quantizer_features)  # [N,Dq], [N,Q], []
                    if self._network_uses_rq_quantizer():
                        commitment_token_count = int(quantizer_features.shape[0])
                        if commitment_distributed_normalizer is None and hasattr(
                            self.pipeline.loss_fn, "prepare_commitment_distributed_normalizer"
                        ):
                            commitment_distributed_normalizer = (
                                self.pipeline.loss_fn.prepare_commitment_distributed_normalizer(commitment_token_count)
                            )

                from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
                    sparse_cat,
                )

                vae_rec_for_vis = None
                decode_training = not use_task_decode_runtime and getattr(
                    self.pipeline.network, "decoder_temporal_mode", "bidirectional"
                ) not in {"causal_mask", "causal"}
                if getattr(self.pipeline.network, "use_dual_latent", False) and quantized is not None:
                    discrete_latent = z.replace(quantized)

                    if use_no_grad_for_vae_decoder:
                        with torch.no_grad():
                            vae_rec = self.pipeline.network.decode(latent, training=decode_training).sample
                        dis_rec = self.pipeline.network.decode(
                            discrete_latent, training=decode_training, discrete_decoder=True
                        ).sample
                        rec = dis_rec
                        vae_rec_for_vis = vae_rec
                    else:
                        vae_rec = self.pipeline.network.decode(latent, training=decode_training).sample
                        dis_rec = self.pipeline.network.decode(
                            discrete_latent, training=decode_training, discrete_decoder=True
                        ).sample
                        rec = sparse_cat([vae_rec, dis_rec], dim=0)
                elif getattr(self.pipeline.network, "use_quantizer", False) and quantized is not None:
                    latent = latent.replace(quantized)
                    rec = self.pipeline.network.decode(latent, training=decode_training).sample
                else:
                    rec = self.pipeline.network.decode(latent, training=decode_training).sample

                x_target = x_input
                if x.has_cls_token() and x_target is not None and x_target.has_cls_token():
                    x_target = x_target.extract_first_token()[1]

                both_paths_in_loss = (
                    not self.pipeline.config.freeze_continuous_path or self.pipeline.config.unfreeze_continuous_decoder
                )
                if getattr(self.pipeline.network, "use_dual_latent", False) and both_paths_in_loss:
                    if x_target is not None:
                        x_target = sparse_cat([x_target, x_target], dim=0)

                from cosmos_framework.data.tokenizer.visual.model_batch import (
                    crop_tensors_to_match,
                    resize_and_crop,
                )
                from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
                    sparse_to_img_list,
                )

                patch_size = self.pipeline.network.patch_size
                if x_target is None:
                    raise RuntimeError("Training reconstruction target sparse tensor is missing.")
                img_list = sparse_to_img_list(x_target, patch_size, task_type=task_type)
                rec_list = sparse_to_img_list(rec, patch_size, task_type=task_type)

                if vae_rec_for_vis is not None:
                    vae_rec_list_for_vis = sparse_to_img_list(vae_rec_for_vis, patch_size, task_type=task_type)

                if not task_type_is(task_type, TaskFamily.IMAGE_TEXT):
                    rec_list = crop_tensors_to_match(rec_list, img_list)
                    uses_native_video_lpips = task_type_is(task_type, TaskFamily.VIDEO_RECONSTRUCTION) and (
                        getattr(self.pipeline.loss_fn, "perceptual_spatial_mode", "shared_crop") == "native_bucket"
                    )
                    # Native video LPIPS consumes the bucket tensors directly.
                    # When VideoMAE is disabled, skip the otherwise-unused
                    # interpolation/crop over every video frame. Images retain
                    # the paired crop for their unchanged CLIP loss.
                    if uses_native_video_lpips and self.pipeline.video_adversary is None:
                        img_resize = img_list
                        rec_resize = rec_list
                        crop_pos = None
                    else:
                        img_resize, crop_pos = resize_and_crop(img_list, crop="random")
                        rec_resize = resize_and_crop(rec_list, crop="given", crop_pos=crop_pos)
                else:
                    img_resize = None
                    rec_resize = None
            else:
                img_list = None
                rec_list = None
                img_resize = None
                rec_resize = None
                pos = None
                commit_loss = None
                quant_indices = None

        # Get logit scale/bias for ITD loss
        logit_scale = None
        logit_bias = None
        teacher_logit_scale = None
        teacher_logit_bias = None
        post_logit_scale = None
        post_logit_bias = None

        if hasattr(self.pipeline.network, "logit_scale") and self.pipeline.network.logit_scale is not None:
            logit_scale = self.pipeline.network.logit_scale.exp()
            logit_bias = self.pipeline.network.logit_bias
            # Teacher logit scale/bias are frozen copies for ITD distillation
            if hasattr(self.pipeline.network, "teacher_logit_scale"):
                teacher_logit_scale = self.pipeline.network.teacher_logit_scale.exp()
                teacher_logit_bias = self.pipeline.network.teacher_logit_bias

        if hasattr(self.pipeline.network, "post_logit_scale") and self.pipeline.network.post_logit_scale is not None:
            post_logit_scale = self.pipeline.network.post_logit_scale.exp()
            post_logit_bias = self.pipeline.network.post_logit_bias

        # Create distributed adapter for loss function
        accelerator = DistributedAdapter(device=device)

        # Get codebook size for usage computation
        codebook_size = getattr(self.pipeline.network, "quantizer_codebook_size", 65536)
        collect_codebook_usage = self.pipeline.metric is None or getattr(
            self.pipeline.metric, "compute_code_usage", True
        )
        loss_quant_indices = quant_indices if collect_codebook_usage else None  # [N,...] or None
        encoder_last_layer: torch.Tensor | None = None
        if getattr(self.pipeline.loss_fn, "lcr_loss_adaptive_weight", False):
            encoder_projection = getattr(self.pipeline.network, "proj", None)
            if not isinstance(encoder_projection, nn.Module) or not hasattr(encoder_projection, "weight"):
                raise TypeError("Adaptive LCR weighting requires network.proj.weight.")
            encoder_last_layer = encoder_projection.weight  # [2L,D]

        # Compute loss
        loss, log_dict = self.pipeline.loss_fn(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_resize,
            rec_resize=rec_resize,
            posteriors=pos,
            image_feat=image_feat,
            post_image_feat=post_image_feat,
            teacher_image_feat=teacher_image_feat,
            text_feat=text_feat,
            commit_loss=commit_loss,
            quant_indices=loss_quant_indices,
            codebook_size=codebook_size,
            task_type=task_type,
            optimizer_idx=0,
            global_step=iteration,
            split="train",
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            teacher_logit_scale=teacher_logit_scale,
            teacher_logit_bias=teacher_logit_bias,
            post_logit_scale=post_logit_scale,
            post_logit_bias=post_logit_bias,
            accelerator=accelerator,
            text_logits=text_logits,
            text_hidden_states=text_hidden_states,
            text_output_projection=text_output_projection,
            text_targets=text_targets,
            segment_ids=text_segment_ids,
            encoder_last_layer=encoder_last_layer,
            commitment_token_count=commitment_token_count,
            itg_distributed_normalizer=itg_distributed_normalizer,
            reconstruction_distributed_normalizer=reconstruction_distributed_normalizer,
            commitment_distributed_normalizer=commitment_distributed_normalizer,
        )

        if num_pooled is not None:
            log_dict[f"train-{task_type}/num_patches"] = num_pooled

        if latent_denoising_stats is not None:
            log_dict[f"train-{task_type}/latent_denoising_level_mean"] = latent_denoising_stats["level_mean"]
            log_dict[f"train-{task_type}/latent_denoising_clean_fraction"] = latent_denoising_stats["clean_fraction"]

        adversarial_config = self.pipeline.config.video_adversarial
        if (
            self.pipeline.video_adversary is not None
            and re.search(adversarial_config.task_pattern, task_type)
            and img_resize is not None
            and rec_resize is not None
        ):
            adversarial_ramp = self.pipeline.video_adversary.weight_ramp(iteration)
            if adversarial_ramp > 0.0:
                # The default reuses the paired crop tensors. The native
                # ablation maps those same sampled positions back to the
                # pre-interpolation clips; reconstruction losses select their
                # spatial view independently.
                use_native_adversarial_view = adversarial_config.spatial_view_source == "native_direct"
                if use_native_adversarial_view:
                    if img_list is None or rec_list is None or crop_pos is None:
                        raise RuntimeError("Native-direct VideoMAE views require paired native reconstruction clips.")
                    adversarial_real = img_list
                    adversarial_fake = rec_list
                    adversarial_crop_positions = crop_pos
                else:
                    adversarial_real = img_resize
                    adversarial_fake = rec_resize
                    adversarial_crop_positions = None
                real_videos, fake_videos = self.pipeline.video_adversary.prepare_paired_batches(
                    adversarial_real,
                    adversarial_fake,
                    shared_crop_positions=adversarial_crop_positions,
                )  # two [V*B,S,3,H,W]
                update_discriminator = self.pipeline.video_adversary.should_update_discriminator(iteration)
                generator_adversarial, discriminator_adversarial, adversarial_metrics = (
                    self.pipeline.video_adversary.compute_losses(
                        real_videos,
                        fake_videos,
                        update_discriminator=update_discriminator,
                    )
                )
                generator_weight = adversarial_ramp * adversarial_config.generator_weight
                loss = loss + generator_weight * generator_adversarial.to(torch.float32)  # []
                if discriminator_adversarial is not None:
                    loss = loss + adversarial_ramp * discriminator_adversarial.to(torch.float32)  # []
                adversarial_prefix = f"train-{task_type}/videomae_gan"
                log_dict[f"{adversarial_prefix}/ramp"] = loss.new_tensor(adversarial_ramp)  # []
                log_dict[f"{adversarial_prefix}/generator_weight"] = loss.new_tensor(generator_weight)  # []
                log_dict[f"{adversarial_prefix}/native_direct"] = loss.new_tensor(
                    float(use_native_adversarial_view)
                )  # []
                log_dict[f"{adversarial_prefix}/spatial_input_size"] = loss.new_tensor(
                    float(real_videos.shape[-1])
                )  # []
                log_dict[f"{adversarial_prefix}/discriminator_update"] = loss.new_tensor(
                    float(update_discriminator)
                )  # []
                for metric_name, metric_value in adversarial_metrics.items():
                    log_dict[f"{adversarial_prefix}/{metric_name}"] = metric_value

        for batch_stat_key in (
            "collate_raw_samples",
            "collate_used_samples",
            "collate_dropped_samples",
            "collate_sample_utilization",
            "collate_output_groups",
        ):
            batch_stat_value = data_batch.get(batch_stat_key)
            if batch_stat_value is not None:
                log_dict[f"train-{task_type}/{batch_stat_key}"] = batch_stat_value.detach().float()

        # Fail fast on invalid loss values to avoid opaque CUDA failures later.
        _assert_finite_training_loss(loss, iteration=iteration, task_type=task_type)

        # Build output batch
        # In dual latent mode, rec_list contains [vae_rec, discrete_rec] concatenated
        # Exception: S2 mode (freeze_continuous_path) has discrete only in rec_list, VAE separate
        if getattr(self.pipeline.network, "use_dual_latent", False) and rec_list is not None:
            if self.pipeline.config.freeze_continuous_path and vae_rec_list_for_vis is not None:
                # S2 mode: rec_list is discrete only, VAE is stored separately
                rec_vae = vae_rec_list_for_vis[0] if vae_rec_list_for_vis else None
                rec_discrete = rec_list[0] if rec_list else None
            else:
                # Joint training: split concatenated rec_list
                if len(rec_list) % 2 != 0:
                    logging.warning(
                        f"Dual latent mode expects even rec_list length, got {len(rec_list)}. "
                        "Visualization may show mismatched samples."
                    )
                half = len(rec_list) // 2
                rec_vae = rec_list[0] if rec_list else None
                rec_discrete = rec_list[half] if len(rec_list) > half else None
            inputs_vis = img_list[0] if img_list else None
        else:
            rec_vae = rec_list[0] if rec_list else None
            rec_discrete = None
            inputs_vis = img_list[0] if img_list else None

        # Custom loss implementations may emit codebook logs without using the
        # gated indices above, so retain the output-side policy as a safeguard.
        if self.pipeline.metric is not None and not getattr(self.pipeline.metric, "compute_code_usage", True):
            codebook_keys = [k for k in log_dict.keys() if "codebook" in k or "active_codes" in k]
            for k in codebook_keys:
                del log_dict[k]

        output_batch = {
            "reconstructions": rec_vae,
            "reconstructions_discrete": rec_discrete,
            "inputs": inputs_vis,
            "loss_dict": log_dict,
            "task_type": task_type,
        }

        return output_batch, loss

    @staticmethod
    def _scalar_to_float(value: Any) -> float | None:
        """Return a scalar metric value as float when possible."""
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            return float(value.detach().float().item())
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @torch.no_grad()
    def _compute_text_decoder_validation_metrics(
        self,
        text_logits: torch.Tensor | None,
        text_targets: torch.Tensor,
        segment_ids: torch.Tensor | None,
        *,
        text_hidden_states: torch.Tensor | None = None,
        text_output_projection: nn.Module | None = None,
        logit_chunk_size: int | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Compute token-weighted validation metrics for text-decoder supervision.

        Dense logits remain the default for API compatibility. Supplying hidden
        states, an LM head, and a positive chunk size bounds vocabulary-logit
        materialization to ``[logit_chunk_size,Vocab]``.
        """
        has_chunked_text_output = text_hidden_states is not None or text_output_projection is not None
        if has_chunked_text_output and (text_hidden_states is None or text_output_projection is None):
            raise ValueError("text_hidden_states and text_output_projection must be provided together.")
        if text_logits is not None and has_chunked_text_output:
            raise ValueError("Provide either text_logits or text_hidden_states, not both.")
        if text_logits is None and not has_chunked_text_output:
            raise ValueError("Text decoder validation requires logits or hidden states with an output projection.")
        if has_chunked_text_output and (logit_chunk_size is None or logit_chunk_size <= 0):
            raise ValueError(f"logit_chunk_size must be positive for hidden-state validation, got {logit_chunk_size}.")

        shift_targets = text_targets[..., 1:].contiguous()  # [B,T]
        if segment_ids is not None:
            same_segment = (segment_ids[..., 1:] >= 0) & (segment_ids[..., :-1] >= 0)  # [B,T]
            same_segment = same_segment & (segment_ids[..., 1:] == segment_ids[..., :-1])  # [B,T]
            shift_targets = shift_targets.masked_fill(~same_segment, -100)  # [B,T]

        flat_targets = shift_targets.reshape(-1).long()  # [B*T]
        valid_mask = flat_targets != -100  # [B*T]
        num_valid = valid_mask.sum().detach().float()  # []

        if text_hidden_states is not None and text_output_projection is not None:
            if text_hidden_states.shape[:2] != text_targets.shape:
                raise ValueError(
                    "Text hidden-state/target shape mismatch: "
                    f"got {tuple(text_hidden_states.shape[:2])} and {tuple(text_targets.shape)}."
                )
            shift_hidden_states = text_hidden_states[..., :-1, :].contiguous()  # [B,T,D]
            flat_hidden_states = shift_hidden_states.reshape(-1, shift_hidden_states.shape[-1])  # [B*T,D]
            zero = flat_hidden_states.new_zeros((), dtype=torch.float32)  # []
        else:
            assert text_logits is not None
            shift_logits = text_logits[..., :-1, :].contiguous()  # [B,T,Vocab]
            flat_logits = shift_logits.reshape(-1, shift_logits.shape[-1]).float()  # [B*T,Vocab]
            zero = flat_logits.new_zeros(())  # []

        if num_valid.item() == 0:
            metrics = {
                "itg_loss": {"sum": 0.0, "count": 0.0},
                "itg_token_accuracy": {"sum": 0.0, "count": 0.0},
                "itg_num_valid_tokens": {"sum": 0.0, "count": 1.0},
            }
            return metrics, zero

        if text_hidden_states is not None and text_output_projection is not None:
            assert logit_chunk_size is not None
            loss_sum = zero
            correct = zero.clone()  # []
            valid_indices = valid_mask.nonzero(as_tuple=True)[0]  # [N_valid]
            for start_idx in range(0, valid_indices.numel(), logit_chunk_size):
                chunk_indices = valid_indices[start_idx : start_idx + logit_chunk_size]  # [n]
                chunk_hidden_states = flat_hidden_states.index_select(0, chunk_indices)  # [n,D]
                chunk_targets = flat_targets.index_select(0, chunk_indices)  # [n]
                chunk_logits = text_output_projection(chunk_hidden_states).float()  # [n,Vocab]
                loss_sum = loss_sum + F.cross_entropy(  # []
                    chunk_logits,
                    chunk_targets,
                    reduction="sum",
                )
                chunk_predictions = chunk_logits.argmax(dim=-1)  # [n]
                correct = correct + (chunk_predictions == chunk_targets).float().sum()  # []
        else:
            loss_module = getattr(self.pipeline, "loss_fn", None)
            if loss_module is not None and getattr(loss_module, "itg_loss_fn", None) is not None:
                loss_sum = loss_module._compute_itg_loss_sum(flat_logits, flat_targets)  # []
            else:
                loss_sum = F.cross_entropy(  # []
                    flat_logits,
                    flat_targets,
                    ignore_index=-100,
                    reduction="sum",
                )
            predictions = flat_logits.argmax(dim=-1)  # [B*T]
            correct = ((predictions == flat_targets) & valid_mask).float().sum()  # []

        loss_mean = loss_sum / num_valid.clamp(min=1.0)  # []
        num_valid_value = float(num_valid.item())
        metrics = {
            "itg_loss": {"sum": float(loss_sum.detach().float().item()), "count": num_valid_value},
            "itg_token_accuracy": {"sum": float(correct.detach().float().item()), "count": num_valid_value},
            "itg_num_valid_tokens": {"sum": num_valid_value, "count": 1.0},
        }
        return metrics, loss_mean

    def _validation_step_image_vqa(
        self,
        step_inputs: _SparseStepInputs,
        data_batch: dict[str, torch.Tensor],
        iteration: int,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Run tokenizer-native text-decoder validation for image/video VQA tasks."""
        del iteration
        task_type = step_inputs.task_type
        runtime_task_type = step_inputs.runtime_task_type
        feats = step_inputs.feats
        x = step_inputs.x
        text_inputs = data_batch.get(TEXT_INPUTS_KEY)
        text_targets = data_batch.get(TEXT_TARGETS_KEY)
        image_patch_indices = data_batch.get(IMAGE_PATCH_INDICES_KEY)
        text_segment_ids = data_batch.get("segment_ids")
        output_batch: dict[str, Any] = {
            "reconstructions": None,
            "inputs": None,
            "task_type": task_type,
            "metrics": {},
        }

        if (
            not getattr(self.pipeline.network, "use_text_decoder", False)
            or getattr(self.pipeline.network, "text_decoder_wrapper", None) is None
        ):
            raise RuntimeError("Image-VQA validation requires a configured tokenizer text decoder.")
        if text_inputs is None or text_targets is None or image_patch_indices is None:
            raise KeyError("Image-VQA validation requires text_inputs, text_targets, and image_patch_indices.")

        logit_chunk_size = getattr(self.pipeline.config, "text_decoder_logit_chunk_size", None)
        use_chunked_text_projection = logit_chunk_size is not None
        if logit_chunk_size is not None and logit_chunk_size <= 0:
            raise ValueError(f"text_decoder_logit_chunk_size must be positive when set, got {logit_chunk_size}.")

        with self.pipeline._override_network_temporal_batch_sizes_for_task(runtime_task_type):
            _, _, x_no_proj = self.pipeline.network.encode(  # x_no_proj.feats: [N,C]
                x,
                normalize=True,
                compute_image_feat=False,
            )
            text_decoder_output, num_pooled = self.pipeline.network.decode_text(
                input_ids=text_inputs.int(),
                image_feats=x_no_proj,
                image_patch_indices=image_patch_indices,
                segment_ids=text_segment_ids,
                return_hidden_states=use_chunked_text_projection,
            )

        if use_chunked_text_projection:
            metrics, loss = self._compute_text_decoder_validation_metrics(  # loss: []
                text_logits=None,
                text_targets=text_targets,
                segment_ids=text_segment_ids,
                text_hidden_states=text_decoder_output,
                text_output_projection=self.pipeline.network.text_decoder_wrapper.output_projection,
                logit_chunk_size=logit_chunk_size,
            )
        else:
            metrics, loss = self._compute_text_decoder_validation_metrics(  # loss: []
                text_logits=text_decoder_output,
                text_targets=text_targets,
                segment_ids=text_segment_ids,
            )
        metrics["num_patches"] = {"sum": float(num_pooled), "count": 1.0}

        for batch_stat_key in (
            "collate_raw_samples",
            "collate_used_samples",
            "collate_dropped_samples",
            "collate_sample_utilization",
            "collate_output_groups",
        ):
            batch_stat_value = self._scalar_to_float(data_batch.get(batch_stat_key))
            if batch_stat_value is not None:
                metrics[batch_stat_key] = {"sum": batch_stat_value, "count": 1.0}

        output_batch["metrics"] = metrics
        validation_loss = loss.to(device=feats.device)  # []
        return output_batch, validation_loss

    @torch.no_grad()
    def validation_step(
        self,
        data_batch: dict[str, torch.Tensor],
        iteration: int,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Execute a validation step under the compute-precision autocast.

        Mirrors :meth:`training_step`: the body is :meth:`_validation_step_impl` and this
        wrapper only installs autocast, so validation reconstructions are computed in the
        same precision as the training ones rather than in the FP32 parameter dtype.

        Args:
            data_batch: Input batch.
            iteration: Current iteration.

        Returns:
            Tuple of (output_batch dict, loss tensor).
        """
        with self.pipeline._compute_autocast():
            return self._validation_step_impl(data_batch, iteration)

    def _validation_step_impl(
        self,
        data_batch: dict[str, torch.Tensor],
        iteration: int,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Run one validation step. Called by :meth:`validation_step` under autocast.

        Args:
            data_batch: Input batch.
            iteration: Current iteration.

        Returns:
            Tuple of (output_batch dict, loss tensor).
        """
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
            imagenet_classes,
            imagenet_templates,
            resolve_imagenet_label_indices,
        )

        step_inputs = self._build_sparse_step_inputs(
            data_batch,
            default_task_type="image_rec",
            clone_input=True,
        )
        feats = step_inputs.feats
        task_type = step_inputs.task_type
        runtime_task_type = step_inputs.runtime_task_type
        x = step_inputs.x
        x_input = step_inputs.x_input
        if task_type_is(task_type, TaskFamily.IMAGE_VQA):
            return self._validation_step_image_vqa(step_inputs, data_batch, iteration)
        is_image_text_task = task_type_is(task_type, TaskFamily.IMAGE_TEXT)
        # Initialize zero-shot classifier only for tasks that consume the image-text classifier.
        if (
            self.pipeline.config.eval_imagenet_zeroshot
            and is_image_text_task
            and self.pipeline.zeroshot_weights is None
        ):
            self.pipeline.zeroshot_weights = self.pipeline.init_zeroshot_classifier(
                imagenet_classes, imagenet_templates
            )
        is_tokenbench_task = self._is_tokenbench_task(task_type)
        tokenbench_pad_frames = self._get_batch_int(data_batch, TOKENBENCH_PAD_FRAMES_KEY, default=0)
        use_tokenbench_boundary_padding = is_tokenbench_task and tokenbench_pad_frames > 0
        latent_denoising_validation_region = (
            self._latent_denoising_validation_region(task_type)
            if (
                self.pipeline.config.latent_denoising.enabled
                and self.pipeline.config.latent_denoising.validation.enabled
                and self._get_batch_bool(data_batch, TOKENBENCH_ROBUSTNESS_ENABLED_KEY, default=False)
            )
            else None
        )
        latent_denoising_target: torch.Tensor | None = None  # [1,t,3,H,W] | None
        latent_denoising_clean: torch.Tensor | None = None  # [1,t,3,H,W] | None
        latent_denoising_reconstructions: dict[str, torch.Tensor] = {}
        latent_denoising_field_health: dict[str, dict[str, float | int]] = {}
        latent_denoising_field_tail_positions: dict[str, list[int]] = {}
        image_feat = None  # [N,D] | None

        with (
            self.pipeline._override_network_temporal_batch_sizes_for_task(runtime_task_type),
            self.pipeline._override_network_decode_runtime_for_task(runtime_task_type),
        ):
            use_decoder = self.pipeline._network_uses_decoder()
            if use_decoder and use_tokenbench_boundary_padding:
                from cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction import (
                    _dense_media_to_eval_list,
                    _reconstruct_video_with_boundary_padding,
                    _reconstruct_video_with_boundary_padding_and_latent_variants,
                    _sparse_input_to_dense_media,
                )

                dense_input = _sparse_input_to_dense_media(
                    x_input,
                    tuple(self.pipeline.network.patch_size),
                    "video_rec",
                )  # [B,T,H,W,C]
                encode_chunk_size_before_padding = self._get_batch_int(
                    data_batch,
                    TOKENBENCH_ENCODE_CHUNK_SIZE_BEFORE_PADDING_KEY,
                    default=0,
                )
                pixel_trim = self._get_batch_bool(data_batch, TOKENBENCH_PIXEL_TRIM_KEY, default=False)
                if latent_denoising_validation_region is None:
                    dense_reconstruction = _reconstruct_video_with_boundary_padding(
                        model=self.pipeline,
                        dense_runtime=None,
                        dense_input=dense_input,
                        pad_frames=tokenbench_pad_frames,
                        encode_chunk_size_before_padding=encode_chunk_size_before_padding,
                        pixel_trim=pixel_trim,
                        model_timing=None,
                    )  # [B,T,H,W,C]
                else:
                    raw_sample_keys = data_batch.get("__key__")
                    if not isinstance(raw_sample_keys, list | tuple) or len(raw_sample_keys) != 1:
                        raise ValueError("Fixed TokenBench latent-denoising validation requires one stable __key__.")
                    sample_key = str(raw_sample_keys[0])
                    build_visualization = self._get_batch_bool(
                        data_batch,
                        TOKENBENCH_ROBUSTNESS_VISUALIZATION_KEY,
                        default=False,
                    )
                    metric_labels = set(self._latent_denoising_validation_metric_labels())

                    def _build_selected_variants(latent: Any, chunk_start: int) -> dict[str, Any]:
                        latent_variants = self._build_latent_denoising_validation_variants(
                            latent,
                            sample_key=sample_key,
                            chunk_start=chunk_start,
                        )
                        if build_visualization:
                            return latent_variants
                        return {
                            point_label: point_latent
                            for point_label, point_latent in latent_variants.items()
                            if point_label in metric_labels
                        }

                    def _record_latent_field_health(moments: Any, _chunk_start: int) -> None:
                        latent_summaries, low_signal_positions = (
                            self._compute_latent_denoising_validation_latent_summaries(
                                moments,
                                latent_denoising_validation_region,
                            )
                        )
                        latent_denoising_field_health.update(latent_summaries)
                        latent_denoising_field_tail_positions["latent_low_signal"] = low_signal_positions

                    (
                        dense_reconstruction,
                        latent_denoising_target_channels_last,
                        latent_denoising_clean_channels_last,
                        latent_denoising_reconstructions_channels_last,
                    ) = _reconstruct_video_with_boundary_padding_and_latent_variants(
                        model=self.pipeline,
                        dense_input=dense_input,
                        pad_frames=tokenbench_pad_frames,
                        encode_chunk_size_before_padding=encode_chunk_size_before_padding,
                        pixel_trim=pixel_trim,
                        latent_variant_builder=_build_selected_variants,
                        latent_moments_observer=_record_latent_field_health,
                    )
                    latent_denoising_target = latent_denoising_target_channels_last.permute(
                        0, 1, 4, 2, 3
                    ).contiguous()  # [1,t,3,H,W]
                    latent_denoising_clean = latent_denoising_clean_channels_last.permute(
                        0, 1, 4, 2, 3
                    ).contiguous()  # [1,t,3,H,W]
                    latent_denoising_reconstructions = {
                        point_label: point_reconstruction.permute(0, 1, 4, 2, 3).contiguous()
                        for point_label, point_reconstruction in latent_denoising_reconstructions_channels_last.items()
                    }  # {point: [1,t,3,H,W]}
                img_list = _dense_media_to_eval_list(dense_input, task_type="video_rec")
                rec_list = _dense_media_to_eval_list(dense_reconstruction, task_type="video_rec")
            elif use_decoder:
                from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
                    DiagonalGaussianDistribution,
                )
                from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
                    sparse_to_img_list,
                )

                # Only compute image features when validation task needs them (e.g. image_text/retrieval).
                compute_image_feat = task_type_is(task_type, TaskFamily.IMAGE_TEXT, TaskFamily.COCO_RETRIEVAL)
                # Encode and decode
                z, image_feat, _ = self.pipeline.network.encode(
                    x,
                    normalize=True,
                    compute_image_feat=compute_image_feat,
                )

                pos = DiagonalGaussianDistribution(z)
                latent = z.replace(pos.mode())

                # Handle quantization and decode
                use_dual_latent = getattr(self.pipeline.network, "use_dual_latent", False)
                if getattr(self.pipeline.network, "use_quantizer", False):
                    quantizer = self.pipeline.network.quantizer
                    quantizer_dim = getattr(self.pipeline.network, "quantizer_feature_dim", 32)
                    quantized, indices, _ = quantizer(z.feats[:, :quantizer_dim])

                    if use_dual_latent:
                        # Dual latent: decode separately with VAE and discrete decoders
                        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
                            sparse_cat,
                        )

                        discrete_latent = z.replace(quantized)
                        vae_rec = self.pipeline.network.decode(latent, training=False).sample
                        dis_rec = self.pipeline.network.decode(
                            discrete_latent, training=False, discrete_decoder=True
                        ).sample
                        rec = sparse_cat([vae_rec, dis_rec], dim=0)
                    else:
                        latent = latent.replace(quantized)
                        rec = self.pipeline.network.decode(latent, training=False).sample
                else:
                    # No quantizer - just decode VAE latent
                    rec = self.pipeline.network.decode(latent, training=False).sample

                # Handle CLS token
                x_target = x_input
                if x.has_cls_token():
                    x = x.extract_first_token()[1]
                    if x_target is not None and x_target.has_cls_token():
                        x_target = x_target.extract_first_token()[1]

                # Duplicate reconstruction targets for dual latent mode
                if use_dual_latent:
                    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
                        sparse_cat,
                    )

                    if x_target is not None:
                        x_target = sparse_cat([x_target, x_target], dim=0)

                patch_size = self.pipeline.network.patch_size
                if x_target is None:
                    raise RuntimeError("Validation reconstruction target sparse tensor is missing.")
                img_list = sparse_to_img_list(x_target, patch_size, task_type=task_type)
                rec_list = sparse_to_img_list(rec, patch_size, task_type=task_type)
            else:
                img_list = None
                rec_list = None

        if is_tokenbench_task and img_list is not None and rec_list is not None:
            from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
                restore_tokenbench_batch_shapes,
            )

            tokenbench_video_shapes = data_batch.get("video_shape")  # [B,3] | None
            img_list = restore_tokenbench_batch_shapes(img_list, tokenbench_video_shapes)
            rec_list = restore_tokenbench_batch_shapes(rec_list, tokenbench_video_shapes)

        # Build output batch
        output_batch = {
            "reconstructions": rec_list[0] if rec_list else None,
            "inputs": img_list[0] if img_list else None,
            "task_type": task_type,
            "metrics": {},  # Initialize empty, populated below for rec tasks
            # Reconstruction quality is reported through the metrics above;
            # the scalar returned below is only a trainer API placeholder.
            "validation_loss_valid": False,
        }

        # Compute validation metrics only for image reconstruction and
        # TokenBench video reconstruction. Generic video_rec_* stays as a
        # training-task family and should not produce online validation PSNR /
        # SSIM / LPIPS unless it is explicitly routed through TokenBench.
        is_image_rec_task = task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION)
        is_tokenbench_rec_task = self._is_tokenbench_task(task_type)
        should_compute_validation_metrics = is_image_rec_task or is_tokenbench_rec_task
        validation_metric = None
        if img_list is not None and rec_list is not None and should_compute_validation_metrics:
            validation_metric = self._get_validation_metric()

        if (
            validation_metric is not None
            and img_list is not None
            and rec_list is not None
            and should_compute_validation_metrics
        ):
            if is_tokenbench_rec_task:
                from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
                    merge_metric_payloads,
                    summarize_tokenbench_batch_metrics,
                )

                tokenbench_device = rec_list[0].device if rec_list else feats.device
                tokenbench_metrics = summarize_tokenbench_batch_metrics(
                    original_videos=img_list,
                    reconstructed_videos=rec_list,
                    device=tokenbench_device,
                    compute_lpips=self.pipeline.config.eval_lpips,
                )
                output_batch["metrics"] = merge_metric_payloads(output_batch["metrics"], tokenbench_metrics)
                if (
                    latent_denoising_validation_region is not None
                    and latent_denoising_target is not None
                    and latent_denoising_clean is not None
                ):
                    latent_denoising_metrics, error_tail_positions = (
                        self._compute_latent_denoising_validation_summaries(
                            target=latent_denoising_target,
                            clean_reconstruction=latent_denoising_clean,
                            noisy_reconstructions=latent_denoising_reconstructions,
                            validation_region=latent_denoising_validation_region,
                        )
                    )
                    latent_denoising_field_tail_positions.update(error_tail_positions)
                    output_batch["latent_denoising_field_tail_positions"] = {
                        "position_count": (
                            latent_denoising_validation_region.image_height
                            // latent_denoising_validation_region.spatial_block_size
                            * (
                                latent_denoising_validation_region.image_width
                                // latent_denoising_validation_region.spatial_block_size
                            )
                        ),
                        "positions": dict(latent_denoising_field_tail_positions),
                    }
                    output_batch["metrics"].update(latent_denoising_metrics)
                    output_batch["metrics"].update(latent_denoising_field_health)
                    if build_visualization:
                        output_batch["latent_denoising_visualization"] = {
                            "Ground truth": latent_denoising_target[0].detach(),  # [t,3,H,W]
                            "Clean": latent_denoising_clean[0].detach(),  # [t,3,H,W]
                            **{
                                f"tau={level:g}": latent_denoising_reconstructions[
                                    self._format_corruption_level(level)
                                ][0].detach()
                                for level in self.pipeline.config.latent_denoising.validation.corruption_levels
                            },
                        }

                if img_list:
                    output_batch["trace_inputs"] = img_list[0].detach()  # [T,C,H,W]
                    output_batch["trace_reconstructions"] = rec_list[0].detach()  # [T,C,H,W]
            else:
                # ImageNet retains its fixed-256 metric view; DAVIS uses the
                # complete fixed-resolution loader tensor without another crop.
                img_resized, rec_resized = _prepare_image_reconstruction_metric_lists(
                    task_type,
                    img_list,
                    rec_list,
                )

                # Stack into batched tensors
                img_stacked = stack_with_bounded_inputs(img_resized, dim=0)  # [B,T,C,H,W] or [B,C,H,W]
                rec_stacked = stack_with_bounded_inputs(rec_resized, dim=0)  # [B,T,C,H,W] or [B,C,H,W]

                # Normalize to [0, 1] range for metrics
                img_normalized = (img_stacked.clamp(-1.0, 1.0) + 1.0) / 2.0  # [B,T,C,H,W] or [B,C,H,W]
                rec_normalized = (rec_stacked.clamp(-1.0, 1.0) + 1.0) / 2.0  # [B,T,C,H,W] or [B,C,H,W]

                # Keep [-1, 1] range for LPIPS
                img_raw = img_stacked.clamp(-1.0, 1.0)  # [B,T,C,H,W] or [B,C,H,W]
                rec_raw = rec_stacked.clamp(-1.0, 1.0)  # [B,T,C,H,W] or [B,C,H,W]

                # Pass batched tensors to metrics
                # inputs/reconstructions are [0, 1] for PSNR/SSIM
                # inputs_raw/reconstructions_raw are [-1, 1] for LPIPS
                if use_dual_latent:
                    # In dual latent mode, split batch: first half = VAE, second half = discrete
                    half = img_normalized.shape[0] // 2
                    if half > 0:
                        # VAE metrics (continuous path)
                        metric_input_vae = {
                            "inputs": img_normalized[:half],
                            "inputs_raw": img_raw[:half],
                        }
                        metric_output_vae = {
                            "reconstructions": rec_normalized[:half],
                            "reconstructions_raw": rec_raw[:half],
                        }
                        metrics_vae = validation_metric(metric_input_vae, metric_output_vae, iteration)
                        output_batch["metrics"].update(metrics_vae)

                        # Discrete metrics
                        metric_input_discrete = {
                            "inputs": img_normalized[half:],
                            "inputs_raw": img_raw[half:],
                        }
                        metric_output_discrete = {
                            "reconstructions": rec_normalized[half:],
                            "reconstructions_raw": rec_raw[half:],
                        }
                        metrics_discrete = validation_metric(metric_input_discrete, metric_output_discrete, iteration)
                        # Add discrete suffix to metric keys
                        for key, value in metrics_discrete.items():
                            output_batch["metrics"][f"{key}_discrete"] = value
                else:
                    metric_input = {"inputs": img_normalized, "inputs_raw": img_raw}
                    metric_output = {"reconstructions": rec_normalized, "reconstructions_raw": rec_raw}
                    metrics = validation_metric(metric_input, metric_output, iteration)
                    output_batch["metrics"].update(metrics)

            # Accumulate FID statistics
            if is_image_rec_task and self.pipeline.config.eval_fid and self.pipeline.fid_metric is not None:
                # Flatten video tensors if needed
                imgs_for_fid = img_normalized
                recs_for_fid = rec_normalized
                if imgs_for_fid.ndim == 5:
                    imgs_for_fid = imgs_for_fid.reshape(-1, *imgs_for_fid.shape[-3:])
                if recs_for_fid.ndim == 5:
                    recs_for_fid = recs_for_fid.reshape(-1, *recs_for_fid.shape[-3:])

                # Handle dual latent mode: compute separate FIDs for VAE and discrete
                if use_dual_latent:
                    # In dual latent mode:
                    # imgs_for_fid: first half = originals
                    # recs_for_fid: first half = VAE, second half = discrete
                    if imgs_for_fid.shape[0] % 2 != 0:
                        logging.warning(
                            f"Dual latent mode expects even batch size for FID, got {imgs_for_fid.shape[0]}. "
                            "FID computation may be incorrect."
                        )
                    half = imgs_for_fid.shape[0] // 2
                    if half == 0:
                        half = 1  # Ensure at least one sample
                    imgs_original = imgs_for_fid[:half]
                    recs_vae = recs_for_fid[:half]
                    recs_discrete = recs_for_fid[half:]

                    # VAE FID: original images vs VAE reconstructions
                    self.pipeline.fid_metric.update(imgs_original, real=True)
                    self.pipeline.fid_metric.update(recs_vae, real=False)

                    # Discrete FID: original images vs discrete reconstructions
                    if self.pipeline.fid_metric_discrete is not None:
                        self.pipeline.fid_metric_discrete.update(imgs_original, real=True)
                        self.pipeline.fid_metric_discrete.update(recs_discrete, real=False)
                else:
                    # Standard case: single reconstruction path
                    self.pipeline.fid_metric.update(imgs_for_fid, real=True)
                    self.pipeline.fid_metric.update(recs_for_fid, real=False)

        # Zero-shot classification for image_text tasks
        if (
            self.pipeline.config.eval_imagenet_zeroshot
            and self.pipeline.zeroshot_weights is not None
            and image_feat is not None
            and is_image_text_task
        ):
            # Compute zero-shot logits
            logits = 100.0 * image_feat @ self.pipeline.zeroshot_weights  # [B, num_classes]
            label_raw = data_batch.get("label")
            if label_raw is not None:
                if isinstance(label_raw, torch.Tensor):
                    raw_labels = label_raw.detach().cpu().tolist()
                    normalized_labels = raw_labels if isinstance(raw_labels, list) else [raw_labels]
                elif isinstance(label_raw, (list, tuple)):
                    normalized_labels = list(label_raw)
                else:
                    normalized_labels = [label_raw]
                label_indices = resolve_imagenet_label_indices(normalized_labels)
                if not label_indices:
                    raise ValueError("ImageNet zero-shot evaluation received an empty label list.")
                label = torch.tensor(label_indices, device=feats.device, dtype=torch.long)  # [B]
                if label.shape[0] != logits.shape[0]:
                    raise ValueError(
                        "ImageNet zero-shot batch has mismatched image and label counts: "
                        f"images={logits.shape[0]}, labels={label.shape[0]}."
                    )
                acc1, acc5 = self.pipeline.accuracy(logits, label, topk=(1, 5))
                batch_size = logits.shape[0]
                # Store sum and count for distributed averaging
                # The sum is scaled by 100 so final result is a percentage
                if "metrics" not in output_batch:
                    output_batch["metrics"] = {}
                output_batch["metrics"]["imagenet_acc1"] = {
                    "sum": acc1.item() * 100.0,  # Number correct * 100
                    "count": batch_size,
                }
                output_batch["metrics"]["imagenet_acc5"] = {
                    "sum": acc5.item() * 100.0,
                    "count": batch_size,
                }

        # COCO image-text retrieval evaluation
        if (
            self.pipeline.config.eval_coco_retrieval
            and image_feat is not None
            and task_type_is(task_type, TaskFamily.COCO_RETRIEVAL)
        ):
            text_tokens = data_batch.get("text")
            caption_counts = data_batch.get("caption_counts")

            if text_tokens is not None:
                text_tokens = text_tokens.to(device=feats.device)
                # Use network's text_encoder if available, otherwise use standalone _text_encoder
                if hasattr(self.pipeline.network, "text_encoder") and self.pipeline.network.text_encoder is not None:
                    text_feat = self.pipeline.network.encode_text(text_tokens, normalize=True)
                elif hasattr(self.pipeline, "_text_encoder") and self.pipeline._text_encoder is not None:
                    text_outputs = self.pipeline._text_encoder(text_tokens)
                    text_feat = F.normalize(text_outputs.pooler_output, dim=-1)
                else:
                    text_feat = None

                if text_feat is not None:
                    self.pipeline.retrieval_image_embeddings.append(image_feat.float().detach().cpu())
                    self.pipeline.retrieval_text_embeddings.append(text_feat.float().detach().cpu())

                    if caption_counts is not None:
                        if isinstance(caption_counts, torch.Tensor):
                            caption_counts = caption_counts.tolist()
                        self.pipeline.retrieval_caption_counts.extend(caption_counts)
                    else:
                        batch_size = image_feat.shape[0]
                        self.pipeline.retrieval_caption_counts.extend([1] * batch_size)

        # Dummy loss for validation
        loss = torch.tensor(0.0, device=feats.device)

        return output_batch, loss
