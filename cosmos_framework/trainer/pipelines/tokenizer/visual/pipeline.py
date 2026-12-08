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

"""UniAE (visual tokenizer) training pipeline: the parameter owner of the split ``uniae/model.py`` ``TokenizerModel``
(OWNERSHIP_MAP M-5.1; RF-024T P3 U2).

The pipeline keeps every registered module and buffer under the source attribute names (``network``, ``loss_fn``,
``video_adversary``, ``metric``, the latent-denoising statistics; RF-024T F4), the EMA weights and their checkpoint
rules, ``forward``, ``state_dict``/``load_state_dict``, and the members that the landed checkpointer and callbacks call on
the model. The objective, the training and validation steps, the hooks and the optimizer construction are
``executor.TokenizerExecutor``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger as logging

from cosmos_framework.checkpoint.uniae.latent_normalization import load_latent_normalization
from cosmos_framework.configs.core import instantiate
from cosmos_framework.data.tokenizer.visual.task_types import (
    TaskFamily,
    normalize_task_type,
    task_type_is,
)
from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer
from cosmos_framework.evaluation.tokenizer.visual.protocol import SEMANTIC_SIGLIP2_REVISION
from cosmos_framework.evaluation.tokenizer.visual.semantic_identity import (
    load_semantic_siglip2_text_encoder,
    materialize_semantic_siglip2_tokenizer_snapshot,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
    RQBottleneck,
)
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import stack_with_bounded_inputs
from cosmos_framework.trainer.optimization.ema import TokenizerEMAModelTracker, get_buffer_name
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.videomae_adversarial import (
    UniAEVideoMAEAdversary,
)

# Standard batch keys
FEATS_KEY = "feats"


COORDS_KEY = "coords"


TASK_TYPE_KEY = "task_type"


RESOLVED_TASK_TYPE_KEY = "resolved_task_type"


RECONSTRUCTION_LATENT_MODES = ("sample", "mean")


class TokenizerPipeline(PipelineBase):
    """Main model class for tokenizer training and inference.

    This class manages all components of tokenizer training:
        - Network (encoder-decoder architecture)
        - Loss functions (reconstruction, perceptual, KL, ITD)
        - Metrics (PSNR, SSIM, codebook usage)
        - EMA tracking

    Args:
        config: ModelConfig with all component configurations.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self._validate_reconstruction_latent_mode()

        # Instantiate components from LazyCall configs
        if config.network is not None:
            self.network = instantiate(config.network)
        else:
            self.network = None
        if config.loss is not None:
            self.loss_fn = instantiate(config.loss)
        else:
            self.loss_fn = None

        if config.video_adversarial.enabled:
            if not config.decoder_only_finetune:
                raise ValueError("VideoMAE adversarial tuning requires decoder_only_finetune=True.")
            self.video_adversary: UniAEVideoMAEAdversary | None = UniAEVideoMAEAdversary(config.video_adversarial)
        else:
            self.video_adversary = None

        if config.metric is not None:
            self.metric = instantiate(config.metric)
        else:
            self.metric = None
        self.validation_metric: Any | None = None

        # EMA tracker - initialized in on_train_start after model is on device
        # This is required by ImaginaireTrainer's EMAModelCallback
        self.ema: TokenizerEMAModelTracker | None = None
        self._ema_loaded_state_keys_override: set[str] | None = None

        # Evaluation components
        self.fid_metric: Any | None = None
        self.fid_metric_discrete: Any | None = None
        self.zeroshot_weights: torch.Tensor | None = None
        self.tokenizer: Any | None = None

        # Initialize FID metrics lazily if enabled.
        # FIDComputer defers feature extractor construction until first use and
        # coordinates one download/cache warmup per node when needed.
        if config.eval_fid:
            fid_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.fid_metric = FIDComputer(device=fid_device, feature=2048, normalize=True)
            # Separate FID metric for discrete reconstruction
            if self.network is not None and getattr(self.network, "use_dual_latent", False):
                self.fid_metric_discrete = FIDComputer(device=fid_device, feature=2048, normalize=True)

        # Retrieval evaluation accumulators
        self.retrieval_image_embeddings: list[torch.Tensor] = []
        self.retrieval_text_embeddings: list[torch.Tensor] = []
        self.retrieval_caption_counts: list[int] = []
        self._set_frozen_perceptual_modules_eval()
        self.register_buffer("_latent_denoising_mean", torch.empty(0), persistent=False)
        self.register_buffer("_latent_denoising_std", torch.empty(0), persistent=False)
        self._initialize_latent_denoising()

    def _validate_reconstruction_latent_mode(self) -> None:
        """Reject unsupported reconstruction posterior selections before model construction."""
        mode = self.config.reconstruction_latent_mode
        if mode not in RECONSTRUCTION_LATENT_MODES:
            raise ValueError(f"reconstruction_latent_mode must be one of {RECONSTRUCTION_LATENT_MODES}, got {mode!r}.")

    def _initialize_latent_denoising(self) -> None:
        """Validate denoising configuration and load deployment latent statistics."""
        config = self.config.latent_denoising
        if not config.enabled:
            return
        if self.network is None:
            raise ValueError("Latent-denoising training requires a tokenizer network.")
        if self.config.freeze_continuous_path and not self.config.decoder_only_finetune:
            raise ValueError("Latent-denoising training requires the continuous decoder to be trainable.")
        if getattr(self.network, "use_quantizer", False):
            raise ValueError("Latent-denoising training currently supports only the continuous UniAE latent path.")
        if not 0.0 <= config.corruption_level_min <= config.corruption_level_max <= 1.0:
            raise ValueError(
                "Latent-denoising corruption levels must satisfy "
                f"0 <= min <= max <= 1, got {config.corruption_level_min} and {config.corruption_level_max}."
            )
        if not 0.0 <= config.clean_sample_probability <= 1.0:
            raise ValueError(
                f"Latent-denoising clean_sample_probability must be in [0,1], got {config.clean_sample_probability}."
            )
        if config.noise_std <= 0.0:
            raise ValueError(f"Latent-denoising noise_std must be positive, got {config.noise_std}.")
        if isinstance(config.corruption_seed, bool) or not isinstance(config.corruption_seed, int):
            raise TypeError(
                f"Latent-denoising corruption_seed must be a nonnegative integer, got {config.corruption_seed!r}."
            )
        if config.corruption_seed < 0:
            raise ValueError(
                f"Latent-denoising corruption_seed must be a nonnegative integer, got {config.corruption_seed}."
            )
        validation_config = config.validation
        if validation_config.enabled:
            if not validation_config.corruption_levels:
                raise ValueError("Latent-denoising validation requires at least one corruption level.")
            if len(set(validation_config.corruption_levels)) != len(validation_config.corruption_levels):
                raise ValueError("Latent-denoising validation corruption levels must be unique.")
            if any(level <= 0.0 or level > 1.0 for level in validation_config.corruption_levels):
                raise ValueError(
                    "Latent-denoising validation corruption levels must be in (0,1], "
                    f"got {validation_config.corruption_levels}."
                )
            metric_corruption_levels = validation_config.metric_corruption_levels
            if metric_corruption_levels is not None:
                if not metric_corruption_levels:
                    raise ValueError("Latent-denoising validation metric corruption levels cannot be empty.")
                if len(set(metric_corruption_levels)) != len(metric_corruption_levels):
                    raise ValueError("Latent-denoising validation metric corruption levels must be unique.")
                unknown_metric_levels = set(metric_corruption_levels) - set(validation_config.corruption_levels)
                if unknown_metric_levels:
                    raise ValueError(
                        "Latent-denoising validation metric corruption levels must be configured reconstruction "
                        f"levels, got unknown levels {sorted(unknown_metric_levels)}."
                    )
            if not validation_config.task_type:
                raise ValueError("Latent-denoising validation requires a task_type.")
            if validation_config.image_height <= 0 or validation_config.image_width <= 0:
                raise ValueError("Latent-denoising validation image dimensions must be positive.")
            if validation_config.spatial_block_size <= 0:
                raise ValueError("Latent-denoising validation spatial_block_size must be positive.")
            if (
                validation_config.image_height % validation_config.spatial_block_size != 0
                or validation_config.image_width % validation_config.spatial_block_size != 0
            ):
                raise ValueError(
                    "Latent-denoising validation geometry must be divisible by spatial_block_size, got "
                    f"geometry=({validation_config.image_height},{validation_config.image_width}) and "
                    f"spatial_block_size={validation_config.spatial_block_size}."
                )
            if not 0.0 < validation_config.tail_fraction <= 1.0:
                raise ValueError(
                    "Latent-denoising validation tail_fraction must be in (0,1], got "
                    f"{validation_config.tail_fraction}."
                )

        latent_channels = int(getattr(self.network, "latent_channels", 0))
        if latent_channels <= 0:
            raise ValueError(f"Tokenizer latent_channels must be positive, got {latent_channels}.")
        mean, std = load_latent_normalization(
            config.latent_norm_path,
            latent_channels=latent_channels,
            backend_args=config.latent_norm_backend_args,
            expected_sidecar_sha256=config.expected_sidecar_sha256,
            expected_checkpoint_path=config.expected_checkpoint_path or None,
            require_checkpoint_identity=config.require_checkpoint_identity,
        )  # [C],[C]
        self._latent_denoising_mean = mean  # [C]
        self._latent_denoising_std = std  # [C]

    @staticmethod
    def _normalize_task_type(task_type: str | list[str] | tuple[str, ...] | None, default: str) -> str:
        """Return a normalized task type string from batch metadata."""
        return normalize_task_type(task_type, default=default)

    def _get_compute_dtype(self) -> torch.dtype:
        """Return the dtype forward/backward compute runs in.

        This is the autocast dtype and the dtype activations are staged in, not the
        dtype of the parameters: those stay FP32 so the parameter itself is the master
        copy the optimizer steps (see :meth:`on_train_start`).
        """
        if self.config.precision == "bfloat16":
            return torch.bfloat16
        if self.config.precision == "float16":
            return torch.float16
        return torch.float32

    def _compute_autocast(self) -> torch.autocast:
        """Return the autocast context that gives FP32 parameters reduced-precision compute.

        Autocast is what replaces casting the weights: it runs the matmul/conv ops in
        ``precision`` while the parameters stay FP32, so activation memory and math
        throughput match the old cast-the-network setup but every optimizer update
        accumulates in FP32. A ``float32`` precision disables it and trains in FP32
        throughout.
        """
        dtype = self._get_compute_dtype()
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype != torch.float32)

    def _resolve_task_random_num_sample_frames_batch_sizes(self, task_type: str) -> list[int] | None:
        """Resolve task-specific train-time temporal batch sizes for the shared tokenizer."""
        if self.network is None:
            return None

        task_override_map = getattr(self.network, "task_random_num_sample_frames_batch_sizes", None)
        if task_override_map is not None:
            override = task_override_map.get(task_type)
            if override is not None:
                return [int(num_frames) for num_frames in override]
        return None

    def _resolve_task_decode_runtime_settings(self, task_type: str) -> dict[str, int] | None:
        """Resolve task-specific decode runtime settings for overlap-aware training slices."""
        if self.network is None:
            return None

        task_override_map = getattr(self.network, "task_decode_runtime_settings", None)
        if task_override_map is None:
            return None

        override = task_override_map.get(task_type)
        if override is None:
            return None

        decoder_window_frames = int(override["decoder_window_frames"])
        decoder_stride_frames = int(override.get("decoder_stride_frames", decoder_window_frames))
        decoder_cache_frames = int(override.get("decoder_cache_frames", 0))
        if decoder_window_frames <= 0:
            raise ValueError(
                f"decoder_window_frames must be positive for task {task_type}, got {decoder_window_frames}"
            )
        if decoder_stride_frames <= 0:
            raise ValueError(
                f"decoder_stride_frames must be positive for task {task_type}, got {decoder_stride_frames}"
            )
        if decoder_cache_frames < 0:
            raise ValueError(
                f"decoder_cache_frames must be non-negative for task {task_type}, got {decoder_cache_frames}"
            )
        patch_size = getattr(self.network, "patch_size", None)
        if patch_size is not None:
            temporal_patch_size = int(patch_size[0])
            if temporal_patch_size <= 0:
                raise ValueError(f"Network temporal patch size must be positive, got {temporal_patch_size}")
            for setting_name, frame_count, allow_zero in (
                ("decoder_window_frames", decoder_window_frames, False),
                ("decoder_stride_frames", decoder_stride_frames, False),
                ("decoder_cache_frames", decoder_cache_frames, True),
            ):
                if allow_zero and frame_count == 0:
                    continue
                if frame_count % temporal_patch_size != 0:
                    raise ValueError(
                        f"{setting_name} must be divisible by temporal patch size {temporal_patch_size} "
                        f"for task {task_type}, got {frame_count}"
                    )
        return {
            "decoder_window_frames": decoder_window_frames,
            "decoder_stride_frames": decoder_stride_frames,
            "decoder_cache_frames": decoder_cache_frames,
        }

    @contextmanager
    def _override_network_temporal_batch_sizes_for_task(
        self,
        task_type: str,
        iteration: int | None = None,
    ) -> Iterator[None]:
        """Temporarily apply task-specific sizes and optional rank-synchronized sampling."""
        if self.network is None or not hasattr(self.network, "random_num_sample_frames_batch_sizes"):
            yield
            return

        override = self._resolve_task_random_num_sample_frames_batch_sizes(task_type)
        if override is None:
            yield
            return

        original_random_sizes = getattr(self.network, "random_num_sample_frames_batch_sizes")
        original_steady_size = getattr(self.network, "num_sample_frames_batch_size", None)
        self.network.random_num_sample_frames_batch_sizes = override
        if len(override) == 1 and original_steady_size is not None:
            self.network.num_sample_frames_batch_size = int(override[0])
        numpy_random_state = None
        sampling_seed = self.config.temporal_batch_size_sampling_seed
        if sampling_seed is not None and iteration is not None:
            seed_payload = f"{sampling_seed}:{iteration}:{task_type}".encode("utf-8")
            synchronized_seed = int.from_bytes(hashlib.blake2s(seed_payload, digest_size=4).digest(), "big")
            numpy_random_state = np.random.get_state()
            np.random.seed(synchronized_seed)
        try:
            yield
        finally:
            if numpy_random_state is not None:
                np.random.set_state(numpy_random_state)
            self.network.random_num_sample_frames_batch_sizes = original_random_sizes
            if original_steady_size is not None:
                self.network.num_sample_frames_batch_size = original_steady_size

    @contextmanager
    def _override_network_decode_runtime_for_task(self, task_type: str) -> Iterator[bool]:
        """Temporarily swap in task-specific inference-style decode runtime settings."""
        if self.network is None:
            yield False
            return

        required_attrs = (
            "inference_num_sample_frames_batch_size",
            "inference_num_sample_frames_stride",
            "inference_kv_cache_size",
        )
        if any(not hasattr(self.network, attr_name) for attr_name in required_attrs):
            yield False
            return

        override = self._resolve_task_decode_runtime_settings(task_type)
        if override is None:
            yield False
            return

        original_settings = {
            "decoder_window_frames": int(getattr(self.network, "inference_num_sample_frames_batch_size")),
            "decoder_stride_frames": int(getattr(self.network, "inference_num_sample_frames_stride")),
            "decoder_cache_frames": int(getattr(self.network, "inference_kv_cache_size")),
        }
        self.network.inference_num_sample_frames_batch_size = override["decoder_window_frames"]
        self.network.inference_num_sample_frames_stride = override["decoder_stride_frames"]
        self.network.inference_kv_cache_size = override["decoder_cache_frames"]
        try:
            yield True
        finally:
            self.network.inference_num_sample_frames_batch_size = original_settings["decoder_window_frames"]
            self.network.inference_num_sample_frames_stride = original_settings["decoder_stride_frames"]
            self.network.inference_kv_cache_size = original_settings["decoder_cache_frames"]

    def _set_frozen_perceptual_modules_eval(self) -> None:
        """Keep frozen perceptual losses in eval mode.

        LPIPS includes dropout layers, while CLIP and I3D perceptual backbones
        may have mode-dependent behavior. These modules are frozen and should
        never switch to train mode when the parent model toggles mode.
        """
        if self.loss_fn is None:
            return

        for module_name in ("perceptual_loss", "clip_loss", "video_i3d_loss"):
            module = getattr(self.loss_fn, module_name, None)
            if isinstance(module, torch.nn.Module):
                module.eval()

    def train(self, mode: bool = True) -> "TokenizerPipeline":
        """Set module mode while pinning frozen perceptual losses to eval.

        Args:
            mode: Whether to set training mode (True) or eval mode (False).

        Returns:
            Self.
        """
        super().train(mode)
        if mode:
            self._set_frozen_perceptual_modules_eval()
        return self

    @contextmanager
    def ema_scope(self, context: str | None = None) -> Iterator[None]:
        """Swap only explicitly tracked reconstruction parameters to EMA.

        The generic scope caches every model parameter even when the tracker
        owns only the decoder. Avoiding copies of the frozen encoder, semantic
        path, and VideoMAE tower materially lowers validation peak memory for
        decoder-only after-stages while preserving the exact EMA swap contract.
        """
        if self.ema is None:
            raise RuntimeError("Tokenizer EMA scope requires an initialized EMA tracker.")
        tracked_parameters = [parameter for parameter in self.parameters() if self.ema.tracks_parameter(parameter)]
        self.ema.cache(tracked_parameters)
        try:
            self.ema.copy_to(self)
            logging.info(f"EMA: switched tracked tokenizer parameters to EMA weights ({context or 'validation'}).")
            yield
        finally:
            self.ema.restore(tracked_parameters)
            logging.info(f"EMA: restored regular tokenizer weights ({context or 'validation'}).")

    def _network_uses_decoder(self) -> bool:
        """Return whether the network decoder is enabled.

        Prefers `network.config.use_decoder` to avoid deprecated direct attribute
        access on ConfigMixin modules.
        """
        if self.network is None:
            return True
        network_cfg = getattr(self.network, "config", None)
        if network_cfg is not None and hasattr(network_cfg, "use_decoder"):
            return bool(getattr(network_cfg, "use_decoder"))
        network_dict = vars(self.network)
        if "use_decoder" in network_dict:
            return bool(network_dict["use_decoder"])
        return True

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Inference forward pass under the compute-precision autocast.

        The body is :meth:`_forward_impl`; this wrapper installs autocast so the pass runs
        in ``config.precision`` against FP32 parameters, matching training. A network that
        was cast to bf16 wholesale outside training is unaffected: autocast is a no-op for
        operands already in the autocast dtype.

        Args:
            batch: Input batch with feats and coords.

        Returns:
            Output batch with reconstructions, latents, and evaluation outputs.
            Note: inputs/reconstructions are LISTS of tensors (one per batch element),
            matching sparse_to_img_list output format.
        """
        with self._compute_autocast():
            return self._forward_impl(batch)

    def _forward_impl(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Run the inference forward pass. Called by :meth:`forward` under autocast.

        Args:
            batch: Input batch with feats and coords.

        Returns:
            Output batch with reconstructions, latents, and evaluation outputs.
        """
        feats = batch[FEATS_KEY]
        coords = batch[COORDS_KEY].int()
        task_type = self._normalize_task_type(batch.get(TASK_TYPE_KEY, "image_rec_p16"), default="image_rec_p16")
        runtime_task_type = self._normalize_task_type(
            batch.get(RESOLVED_TASK_TYPE_KEY, task_type),
            default=task_type,
        )

        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        x = SparseTensor(feats=feats, coords=coords)

        # Get original images for evaluation
        from cosmos_framework.data.tokenizer.visual.model_batch import crop_tensors_to_match
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_img_list

        img_list = sparse_to_img_list(x, self.network.patch_size, task_type=task_type)

        with (
            self._override_network_temporal_batch_sizes_for_task(runtime_task_type),
            self._override_network_decode_runtime_for_task(runtime_task_type),
        ):
            # Only compute image features for tasks that use image-text embeddings.
            compute_image_feat = task_type_is(task_type, TaskFamily.IMAGE_TEXT, TaskFamily.COCO_RETRIEVAL)
            # Encode
            z, image_feat, x_no_proj = self.network.encode(x, normalize=True, compute_image_feat=compute_image_feat)

            # Initialize outputs
            rec_list = None
            rec_discrete_list = None
            quant_indices = None

            # Decode if using decoder
            if self._network_uses_decoder():
                from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
                    DiagonalGaussianDistribution,
                )

                pos = DiagonalGaussianDistribution(z)
                # Evaluation follows the deterministic deployment contract.
                latent = z.replace(pos.mode())

                use_quantizer = getattr(self.network, "use_quantizer", False)
                use_dual_latent = getattr(self.network, "use_dual_latent", False)

                quantized = None
                if use_quantizer:
                    quantizer = self.network.quantizer
                    quantizer_dim = getattr(self.network, "quantizer_feature_dim", 32)
                    quantized, quant_indices, _ = quantizer(z.feats[:, :quantizer_dim])

                # VAE decoder reconstruction
                if use_dual_latent and use_quantizer:
                    # For dual latent: decode with VAE decoder
                    rec = self.network.decode(latent, training=False).sample
                    rec_list = sparse_to_img_list(rec, self.network.patch_size, task_type=task_type)
                    # Crop rec to match img sizes
                    rec_list = crop_tensors_to_match(rec_list, img_list)

                    # Discrete decoder reconstruction
                    discrete_latent = z.replace(quantized)
                    rec_discrete = self.network.decode(discrete_latent, training=False, discrete_decoder=True).sample
                    rec_discrete_list = sparse_to_img_list(rec_discrete, self.network.patch_size, task_type=task_type)
                    rec_discrete_list = crop_tensors_to_match(rec_discrete_list, img_list)
                elif use_quantizer:
                    # Non-dual latent: replace with quantized
                    latent = latent.replace(quantized)
                    rec = self.network.decode(latent, training=False).sample
                    rec_list = sparse_to_img_list(rec, self.network.patch_size, task_type=task_type)
                    rec_list = crop_tensors_to_match(rec_list, img_list)
                else:
                    # No quantizer: just decode VAE latent
                    rec = self.network.decode(latent, training=False).sample
                    rec_list = sparse_to_img_list(rec, self.network.patch_size, task_type=task_type)
                    rec_list = crop_tensors_to_match(rec_list, img_list)

        # Return LISTS of images
        # Each list element is one sample
        return {
            "inputs": img_list,  # list[Tensor], one per batch element
            "reconstructions": rec_list,  # list[Tensor], cropped to match inputs
            "reconstructions_discrete": rec_discrete_list,  # list[Tensor] or None
            "latent": z,
            "image_feat": image_feat,
            "quant_indices": quant_indices,
        }

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Get state dict, excluding recreated loss and validation-metric states."""
        original = super().state_dict(*args, **kwargs)
        # Loss and lazy validation-metric modules are frozen and recreated from
        # configuration. Persisting the latter makes checkpoint membership
        # depend on whether validation happened before the save boundary.
        return {key: value for key, value in original.items() if not key.startswith(("loss_fn.", "validation_metric."))}

    @staticmethod
    def get_ignored_historical_validation_metric_keys(checkpoint_keys: Iterable[str]) -> set[str]:
        """Return checkpoint-only keys from the formerly persisted lazy metric."""
        return {key for key in checkpoint_keys if key.startswith("validation_metric.")}

    @contextmanager
    def override_ema_loaded_state_keys(self, loaded_state_keys: set[str]) -> Iterator[None]:
        """Use exact checkpoint membership for one nested state-dict load.

        DCP loads into a full destination-state template, so keys absent from a
        partial checkpoint can still reach ``load_state_dict``. The checkpointer
        supplies metadata-derived keys here so missing EMA buffers are reconciled
        once using the state that was actually read.
        """
        if self._ema_loaded_state_keys_override is not None:
            raise RuntimeError("EMA loaded-state key override is already active.")
        self._ema_loaded_state_keys_override = set(loaded_state_keys)
        try:
            yield
        finally:
            self._ema_loaded_state_keys_override = None

    def initialize_missing_ema_buffers(self, loaded_state_keys: set[str]) -> int:
        """Initialize destination EMA buffers that were absent from a checkpoint.

        A warm start can make previously frozen parameters trainable, so the
        destination EMA tracker can contain buffers that did not exist in the
        source checkpoint. When the corresponding regular parameter was loaded,
        those buffers must start from its post-load value instead of retaining
        pre-checkpoint initialization values.

        Args:
            loaded_state_keys: State-dict keys actually supplied by the checkpoint.

        Returns:
            Number of EMA buffers initialized from regular parameters.
        """
        if self.ema is None:
            return 0

        torch_compile_buffer_renaming = bool(getattr(self.ema, "torch_compile_buffer_renaming", False))
        initialized_ema_keys: list[str] = []
        with torch.no_grad():
            for name, param in self.named_parameters():
                buffer_name = get_buffer_name(name, torch_compile_buffer_renaming)
                if not hasattr(self.ema, buffer_name):
                    continue
                if name not in loaded_state_keys and f"model.{name}" not in loaded_state_keys:
                    continue
                ema_state_key = f"ema.{buffer_name}"
                if ema_state_key in loaded_state_keys or f"model.{ema_state_key}" in loaded_state_keys:
                    continue
                ema_buffer = getattr(self.ema, buffer_name)  # [...]
                ema_buffer.copy_(param.detach())  # [...]
                initialized_ema_keys.append(ema_state_key)

        if initialized_ema_keys:
            logging.info(
                f"Initialized {len(initialized_ema_keys)} EMA buffer(s) missing from the checkpoint "
                "using post-load regular model weights."
            )
        return len(initialized_ema_keys)

    def get_ignored_historical_rq_ema_keys(self, checkpoint_keys: Iterable[str]) -> set[str]:
        """Return obsolete global-EMA copies of frozen residual-VQ codebooks.

        Historical Stage 1.5/2 setup temporarily made RQ codebook weights
        trainable before constructing the global EMA tracker. Those checkpoints
        therefore contain a redundant global-EMA copy for each codebook. The
        corrected setup keeps codebooks frozen and updates them only through
        their native EMA state, so retaining duplicate buffers would waste a
        codebook-sized allocation for the lifetime of training. Derive the
        obsolete keys from model topology so DCP preflight is independent of
        whether the current EMA tracker has already been constructed.
        """
        if not self.config.freeze_continuous_path or not self.config.ema.enabled or self.network is None:
            return set()

        quantizer = getattr(self.network, "quantizer", None)
        if not isinstance(quantizer, RQBottleneck):
            return set()

        checkpoint_key_set = set(checkpoint_keys)
        torch_compile_buffer_renaming = bool(getattr(self.ema, "torch_compile_buffer_renaming", False))
        codebook_weight_ids = {id(codebook.weight) for codebook in quantizer.codebooks}
        ignored_keys: set[str] = set()
        # Match TokenizerEMAModelTracker's deduplicated named_parameters() traversal.
        # A shared RQ codebook historically emitted only its first-stage key.
        for parameter_name, parameter in self.named_parameters():
            if (
                id(parameter) not in codebook_weight_ids
                or parameter.requires_grad
                or not parameter_name.startswith("network.quantizer.codebooks.")
                or not parameter_name.endswith(".weight")
            ):
                continue
            buffer_name = get_buffer_name(parameter_name, torch_compile_buffer_renaming)
            if self.ema is not None and hasattr(self.ema, buffer_name):
                continue
            state_key = f"ema.{buffer_name}"
            if state_key in checkpoint_key_set:
                ignored_keys.add(state_key)
        return ignored_keys

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Load state dict with shape mismatch tolerance and EMA reinitialization.

        When loading a checkpoint that lacks some or all EMA keys (e.g., a
        pretrained network-only checkpoint or a warm start that unfreezes new
        parameters), the missing EMA buffers would retain their pre-checkpoint
        values. This method reinitializes each missing EMA buffer from the
        corresponding loaded model weight.

        Args:
            state_dict: State dictionary to load.
            strict: Whether to strictly enforce matching keys.
            assign: Whether to assign checkpoint tensors instead of copying into existing tensors.
        """
        # Handle shape mismatches gracefully for non-strict warm starts while
        # preserving PyTorch's fail-fast contract for strict resumes.
        current_state = self.state_dict()
        filtered_state: dict[str, Any] = {}
        unexpected_keys: list[str] = []
        shape_mismatch_errors: list[str] = []
        ignored_historical_rq_ema_keys = self.get_ignored_historical_rq_ema_keys(state_dict)
        ignored_historical_validation_metric_keys = self.get_ignored_historical_validation_metric_keys(state_dict)

        for key, value in state_dict.items():
            if key in current_state:
                if current_state[key].shape == value.shape:
                    filtered_state[key] = value
                else:
                    shape_mismatch_errors.append(
                        f"size mismatch for {key}: copying a param with shape {value.shape} from checkpoint, "
                        f"the shape in current model is {current_state[key].shape}."
                    )
                    logging.warning(
                        f"Shape mismatch for {key}: expected {current_state[key].shape}, got {value.shape}. Skipping."
                    )
            elif key not in ignored_historical_rq_ema_keys and key not in ignored_historical_validation_metric_keys:
                unexpected_keys.append(key)

        if ignored_historical_rq_ema_keys:
            logging.info(
                f"Ignored {len(ignored_historical_rq_ema_keys)} obsolete global EMA copy/copies "
                "of residual-VQ codebook weights."
            )
        if ignored_historical_validation_metric_keys:
            logging.info(
                f"Ignored {len(ignored_historical_validation_metric_keys)} historical lazy validation-metric "
                "checkpoint key(s)."
            )

        load_result = super().load_state_dict(filtered_state, strict=False, assign=assign)
        # Loss modules are frozen, recreated from config, and intentionally omitted by state_dict().
        # Do not expose those expected omissions as DCP resume failures.
        load_result.missing_keys[:] = [key for key in load_result.missing_keys if not key.startswith("loss_fn.")]
        load_result.unexpected_keys.extend(unexpected_keys)

        # Reinitialize EMA per key. A global "has EMA" check is insufficient for
        # warm starts where the destination tracks newly trainable parameters.
        loaded_state_keys = self._ema_loaded_state_keys_override
        if loaded_state_keys is None:
            loaded_state_keys = set(filtered_state)
        self.initialize_missing_ema_buffers(loaded_state_keys)

        if strict:
            error_messages: list[str] = []
            if load_result.unexpected_keys:
                unexpected_key_names = ", ".join(f'"{key}"' for key in load_result.unexpected_keys)
                error_messages.append(f"Unexpected key(s) in state_dict: {unexpected_key_names}.")
            if load_result.missing_keys:
                missing_key_names = ", ".join(f'"{key}"' for key in load_result.missing_keys)
                error_messages.append(f"Missing key(s) in state_dict: {missing_key_names}.")
            error_messages.extend(shape_mismatch_errors)
            if error_messages:
                formatted_errors = "\n\t".join(error_messages)
                raise RuntimeError(
                    f"Error(s) in loading state_dict for {self.__class__.__name__}:\n\t{formatted_errors}"
                )

        return load_result

    def init_zeroshot_classifier(
        self,
        classnames: list[str],
        templates: list[str],
    ) -> torch.Tensor:
        """Initialize zero-shot classifier weights for ImageNet evaluation.

        This method creates a classifier by encoding text prompts for each class
        and averaging the embeddings.

        Args:
            classnames: List of ImageNet class names.
            templates: List of prompt templates (e.g., "a photo of a {}").

        Returns:
            Zero-shot classifier weight matrix [embed_dim, num_classes].
        """
        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer

        self.tokenizer = TextTokenizer(
            tokenizer_name="siglip2",
            revision=SEMANTIC_SIGLIP2_REVISION,
            tokenizer_snapshot_path=str(materialize_semantic_siglip2_tokenizer_snapshot()),
        )

        # Get device from encoder parameters
        device = next(self.network.encoder.parameters()).device

        # Load a separate canonical text encoder on-demand for zero-shot eval.
        # Stage 2's visual encoder inherits from Stage 1 which was trained with text alignment,
        # so image features are still in SigLIP2's semantic space
        # Store outside the registered checkpoint module tree: the reportable
        # evaluator attests this external dependency independently on every rank.
        text_encoder = getattr(self, "_offline_semantic_text_encoder", None)
        if text_encoder is None:
            text_encoder, _ = load_semantic_siglip2_text_encoder(device)
            object.__setattr__(self, "_offline_semantic_text_encoder", text_encoder)

        zeroshot_weights = []

        for classname in classnames:
            texts = [template.format(classname) for template in templates]
            texts = self.tokenizer(texts)
            text_outputs = text_encoder(texts.to(device))
            class_embeddings = text_outputs.pooler_output
            class_embeddings = F.normalize(class_embeddings, dim=-1)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)

        zeroshot_weights = stack_with_bounded_inputs(zeroshot_weights, dim=1).to(device)  # [D,num_classes]

        # Match the dtype the encoder emits image features in, which is the compute
        # dtype rather than the (FP32) encoder parameter dtype.
        zeroshot_weights = zeroshot_weights.to(self._get_compute_dtype())

        return zeroshot_weights

    @torch.no_grad()
    def accuracy(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        topk: tuple[int, ...] = (1,),
    ) -> list[torch.Tensor]:
        """Compute top-k accuracy.

        Args:
            output: Logits [batch_size, num_classes].
            target: Ground truth labels [batch_size].
            topk: Tuple of k values to compute accuracy for.

        Returns:
            List of accuracy tensors for each k.
        """
        pred = output.topk(max(topk), 1, True, True)[1].t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        return [correct[:k].reshape(-1).float().sum(0, keepdim=True) for k in topk]
