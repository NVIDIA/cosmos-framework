# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""ReasonerPipeline: the standalone reasoner (VLM) pipeline and state owner.

Owns the HF model (``self.model``), its parallel dims and freeze state, input
representation (true-packing preparation, MoE token mask), forward execution, routing
metadata access and model serialization. Construction runs in ``runtime/manifests/reasoner.py``, which may reach the
model, transform and checkpoint owners. The training step, objective and update hooks
belong to the reasoner executor.
"""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.modules.module import _IncompatibleKeys

from cosmos_framework.data.sequence_packing.reasoner.true_packing import (
    TRUE_PACKING_CPU_PREPARED_KEY,
    TRUE_PACKING_MODEL_TYPES,
    assert_packing_temporal_inputs_supported,
)
from cosmos_framework.model.attention.attention_chunks import plan_varlen_attention_chunks
from cosmos_framework.runtime.profiling.method_timer import GradMark
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.reasoner.config import (
    ReasonerExecutorConfig,
    ReasonerPipelineConfig,
)

if TYPE_CHECKING:
    from cosmos_framework.configs.base.defaults.reasoner_policy import VLMModelConfig

_SOUND_UND_ENCODER_STATE_PREFIX = "model.model.sound_und_model.encoder."


def _is_sound_und_encoder_state_dict_key(key: str) -> bool:
    """Match only the standalone VLM's audio encoder state namespace."""
    canonical_key = key.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
    return canonical_key.startswith(_SOUND_UND_ENCODER_STATE_PREFIX)


class ReasonerPipeline(PipelineBase):
    """Config-instantiable reasoner pipeline for VLM training.

    Args:
        config:          ReasonerPipelineConfig (parallelism, compile, AC, precision,
                         policy, freeze, ema, deterministic).
        executor_config: ReasonerExecutorConfig; its objective settings that model
                         construction reads are bound before setup.
        checkpoint:      root CheckpointConfig (load_path, load_from_object_store).
    """

    config: "ReasonerPipelineConfig | VLMModelConfig"
    model: torch.nn.Module
    hf_config: Any
    parallel_dims: Any
    precision: torch.dtype
    _set_moe_token_mask: Callable[[torch.Tensor | None], None]
    lbl_metadata: Callable[[], Any]
    _window_normalize_weighted_ce: bool
    emits_exact_validation_stats: bool = True

    def __init__(
        self, config: ReasonerPipelineConfig, executor_config: ReasonerExecutorConfig, checkpoint: Any
    ) -> None:
        from cosmos_framework.runtime.manifests.reasoner import initialize_reasoner_pipeline

        initialize_reasoner_pipeline(self, config, executor_config, checkpoint)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        config: ReasonerPipelineConfig,
        hf_config: Any,
        parallel_dims: Any = None,
        set_token_mask: Callable[[torch.Tensor | None], None] | None = None,
        routing_metadata: Callable[[], Any] | None = None,
    ) -> "ReasonerPipeline":
        """Own an already materialized logits model without rebuilding its parameters.

        The caller owns construction/parallelization; this pipeline owns the resulting module.
        The executor still owns CE, auxiliary losses and accumulation. Optional routing hooks
        adapt model capabilities without importing an application into the framework.
        """
        from cosmos_framework.configs.core.ownership import copy_owned_config

        if config.sound_und or config.policy.enable_fused_weighted_ce:
            raise ValueError("from_model expects a logits model; audio/fused-loss construction uses the manifest")
        if parallel_dims is not None and parallel_dims.cp_enabled:
            raise ValueError("from_model logits execution requires context parallelism disabled")
        # The routed-expert grouped GEMM is applied by the reasoner's parallelize(), which this path
        # skips: the caller parallelized the model, so a non-default choice here would be ignored.
        if config.moe.grouped_gemm != "torch":
            raise ValueError(
                f"from_model cannot apply moe.grouped_gemm={config.moe.grouped_gemm!r}: only the "
                "framework's parallelize() selects the routed-expert grouped GEMM; leave it 'torch' here"
            )
        pipeline = cls.__new__(cls)
        PipelineBase.__init__(pipeline)
        pipeline.config = copy_owned_config(config)
        pipeline.model = model
        pipeline.hf_config = hf_config
        pipeline.parallel_dims = parallel_dims
        pipeline.precision = getattr(torch, config.precision)
        pipeline._set_moe_token_mask = set_token_mask or (lambda _mask: None)
        pipeline.lbl_metadata = routing_metadata or (lambda: None)
        pipeline._window_normalize_weighted_ce = bool(
            config.policy.use_weighted_ce and config.policy.normalize_weighted_ce_over_accumulation_window
        )
        return pipeline

    def _prepare_true_packing(self, data: dict[str, Any]) -> None:
        """Prepare packed positions and varlen metadata for supported Qwen decoders."""
        true_packing = data.get("true_packing", False)
        if true_packing is False:
            return
        if true_packing is not True:
            raise TypeError("true_packing must be a Python bool")
        cp_size = self.parallel_dims.cp_size if self.parallel_dims is not None else 1
        loader_cp_size = data.get("context_parallel_size", 1)
        if loader_cp_size != cp_size:
            raise ValueError(f"Loader CP={loader_cp_size} must match model CP={cp_size}")
        if self.hf_config.model_type not in TRUE_PACKING_MODEL_TYPES:
            raise NotImplementedError(
                f"True packing is validated only for {sorted(TRUE_PACKING_MODEL_TYPES)}; "
                f"got model_type={self.hf_config.model_type!r}"
            )
        # CP1 permits ordinary CE; non-audio MoE packing with CP > 1 requires fused CE.
        if (
            self.hf_config.model_type == "qwen3_vl_moe"
            and cp_size > 1
            and not self.config.sound_und
            and not self.config.policy.enable_fused_weighted_ce
        ):
            raise ValueError("Qwen3-VL MoE packing requires fused weighted CE")
        if self.config.policy.attn_implementation != "cosmos":
            raise NotImplementedError(
                "True packing requires policy.attn_implementation='cosmos'; other backends may "
                "ignore varlen metadata and permit cross-sample attention"
            )
        if self.config.policy.use_weighted_ce and not (
            self._window_normalize_weighted_ce
            or getattr(self.config.policy, "normalize_loss_per_local_microbatch", False)
        ):
            raise ValueError(
                "True packing with weighted CE requires "
                "policy.normalize_weighted_ce_over_accumulation_window=True or normalize_loss_per_local_microbatch=True. "
                "Use the same normalization in packed and padded runs to preserve the objective."
            )
        if data.pop(TRUE_PACKING_CPU_PREPARED_KEY, None) is not True:
            raise RuntimeError(
                "true-packed batches must carry CPU-precomputed position_ids; construct them in the "
                "packing dataloader before the trainer H2D copy"
            )
        assert_packing_temporal_inputs_supported(data)
        seq_lens = data.pop("seq_lens")
        if not isinstance(seq_lens, list) or not all(isinstance(length, int) for length in seq_lens):
            raise TypeError("seq_lens must be a list of Python ints")
        packed_cu_seq_lens = data.pop("packed_cu_seq_lens")
        packed_max_length = data.pop("packed_max_length")
        if not isinstance(packed_cu_seq_lens, torch.Tensor) or packed_cu_seq_lens.dtype != torch.int32:
            raise TypeError("packed_cu_seq_lens must be one int32 tensor")
        if not isinstance(packed_max_length, int):
            raise TypeError("packed_max_length must be a Python int")

        position_ids = data.get("position_ids")
        input_ids = data.get("input_ids")
        if not isinstance(position_ids, torch.Tensor) or position_ids.dtype != torch.long:
            raise TypeError("CPU-precomputed position_ids must be one int64 tensor")
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("true-packed input_ids must be a tensor")
        expected_position_shape = (3, 1, input_ids.shape[1])
        if tuple(position_ids.shape) != expected_position_shape:
            raise ValueError(
                f"true-packed position_ids must have shape {expected_position_shape}, got {tuple(position_ids.shape)}"
            )
        if position_ids.device != input_ids.device:
            raise ValueError(
                "position_ids and input_ids must be moved to the same device by the trainer; "
                f"got {position_ids.device} and {input_ids.device}"
            )

        # Assign the same cumulative-boundary tensor object to Q and K after its one H2D copy.
        # Qwen attention and weighted CE consume these same conversation boundaries.
        data["cu_seq_lens_q"] = packed_cu_seq_lens
        data["cu_seq_lens_k"] = packed_cu_seq_lens
        data["max_length_q"] = packed_max_length
        data["max_length_k"] = packed_max_length

        budget = getattr(self.config.policy, "qwen3_vl_decoder_attention_max_padded_tokens", 0)
        if budget:
            if self.hf_config.model_type not in {"qwen3_vl", "qwen3_vl_moe"}:
                raise ValueError("Bounded decoder varlen attention requires Qwen3-VL")
            lengths = list(seq_lens)
            padding = input_ids.shape[1] - sum(lengths)
            if padding < 0:
                raise ValueError("Packed logical lengths exceed the physical row")
            if padding:
                lengths.append(padding)
            if packed_cu_seq_lens.numel() != len(lengths) + 1:
                raise ValueError("Packed boundaries must include every conversation and the padding tail")
            # Plan once from CPU integers, before CP shards the decoder sequence.
            # Each attention head owner applies these global boundaries after all-to-all.
            data["decoder_attention_chunks"] = plan_varlen_attention_chunks(lengths, budget)
        else:
            data.pop("decoder_attention_chunks", None)

        data.pop("true_packing", None)

    def phase_timing_targets(
        self,
    ) -> tuple[dict[str, tuple[Any, str]], dict[str, tuple[list[GradMark], list[GradMark]]]]:
        """What ``IterSpeed`` times per step, by phase: ``(forward, backward)``.

        ``forward`` maps a phase to the ``(owner, method name)`` a ``MethodTimer`` brackets; ``backward`` maps a
        phase to the start and end ``GradMark`` lists of a ``BackwardSpanTimer``. Phases are left out for parts
        the model does not have:

        - ``decoder``: the language model's forward; its backward runs from the gradient reaching its output to
          the gradient reaching its ``inputs_embeds``, activation-checkpoint recomputation included.
        - ``vision``: the vision tower's forward; its backward runs from the tower's output to its patch
          embedding's output (the first layer, which the backward reaches last).
        - ``vision_exchange``: balanced CP vision's all-to-all (``exchange_visual_tokens``); 0 with span-local
          encoding, which does not call it.
        - ``sound``: the audio encoder's forward; its backward runs to the output of its first convolution.
        """
        from cosmos_framework.model.reasoner.qwen3_vl import single_vision_forward

        forward: dict[str, tuple[Any, str]] = {}
        backward: dict[str, tuple[list[GradMark], list[GradMark]]] = {}
        sound_owner = next((module for module in self.model.modules() if hasattr(module, "sound_und_model")), None)
        sound = getattr(getattr(sound_owner, "sound_und_model", None), "encoder", None)
        if isinstance(sound, torch.nn.Module):
            forward["sound_fwd"] = (sound, "forward")
            stem = getattr(getattr(sound, "encoder", None), "conv2d1", None)
            ends = [GradMark(stem, "forward")] if isinstance(stem, torch.nn.Module) else []
            backward["sound_bwd"] = ([GradMark(sound, "forward")], ends)
        owner = next(
            (
                module
                for module in self.model.modules()
                if hasattr(module, "language_model") and hasattr(module, "visual")
            ),
            None,
        )
        if owner is not None:
            vision, decoder = owner.visual, owner.language_model
            forward["vision_fwd"] = (vision, "forward")
            forward["vision_exchange_fwd"] = (single_vision_forward, "exchange_visual_tokens")
            forward["decoder_fwd"] = (decoder, "forward")
            backward["decoder_bwd"] = ([GradMark(decoder, "forward")], [GradMark(decoder, "forward", "inputs_embeds")])
            backward["vision_exchange_bwd"] = (
                [GradMark(single_vision_forward, "exchange_visual_tokens")],
                [GradMark(single_vision_forward, "exchange_visual_tokens", 0)],
            )
            patch_embed = getattr(vision, "patch_embed", None)
            ends = [GradMark(patch_embed, "forward")] if isinstance(patch_embed, torch.nn.Module) else []
            backward["vision_bwd"] = ([GradMark(vision, "forward")], ends)
        return forward, backward

    def training_forward(self, data: dict[str, Any], labels: torch.Tensor, iteration: int) -> Any:
        """Run the HF model for one training microbatch; logits or the fused Qwen3.5 caption loss."""
        forward_loss_kwargs = (
            {"labels": labels} if getattr(self.config.policy, "enable_fused_weighted_ce", False) else {}
        )
        logits = self.model(_probe_step=iteration, _probe_tag="native", **forward_loss_kwargs, **data)
        return logits

    def validation_forward(self, data: dict[str, Any], labels: torch.Tensor) -> Any:
        """Run the HF model for one validation batch; logits or the fused Qwen3.5 caption loss."""
        forward_loss_kwargs = (
            {"labels": labels} if getattr(self.config.policy, "enable_fused_weighted_ce", False) else {}
        )
        logits = self.model(**forward_loss_kwargs, **data)
        return logits

    def state_dict(
        self,
        destination: dict[str, Any] | None = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, Any]:
        """Optionally omit the immutable artifact-backed audio encoder."""
        state_dict = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        exclude_encoder = (
            self.config.sound_und and self.config.sound_und_config.exclude_frozen_encoder_from_training_checkpoint
        )
        if not exclude_encoder:
            return state_dict

        for key in tuple(state_dict):
            if (not prefix or key.startswith(prefix)) and _is_sound_und_encoder_state_dict_key(
                key.removeprefix(prefix)
            ):
                del state_dict[key]
        return state_dict

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> _IncompatibleKeys:
        """Restore trainable state while preserving an excluded encoder artifact."""
        exclude_encoder = (
            self.config.sound_und and self.config.sound_und_config.exclude_frozen_encoder_from_training_checkpoint
        )
        if not exclude_encoder:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

        filtered_state_dict = OrderedDict(
            (key, value) for key, value in state_dict.items() if not _is_sound_und_encoder_state_dict_key(key)
        )
        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            filtered_state_dict._metadata = metadata  # type: ignore[attr-defined]

        incompatible = super().load_state_dict(filtered_state_dict, strict=False, assign=assign)
        missing_keys = [key for key in incompatible.missing_keys if not _is_sound_und_encoder_state_dict_key(key)]
        unexpected_keys = list(incompatible.unexpected_keys)
        if strict and (missing_keys or unexpected_keys):
            errors = []
            if missing_keys:
                errors.append(f"Missing key(s): {', '.join(repr(key) for key in missing_keys)}")
            if unexpected_keys:
                errors.append(f"Unexpected key(s): {', '.join(repr(key) for key in unexpected_keys)}")
            raise RuntimeError(f"Error(s) in loading state_dict for {type(self).__name__}: " + "; ".join(errors))
        return _IncompatibleKeys(missing_keys, unexpected_keys)
