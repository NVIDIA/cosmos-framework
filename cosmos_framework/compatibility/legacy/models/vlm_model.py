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

from collections.abc import Iterator, Mapping
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from torch.nn.modules.module import _IncompatibleKeys

from cosmos_framework.configs.base.defaults.reasoner_policy import VLMModelConfig
from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.runtime.manifests import reasoner
from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor, validation_step_core
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline


class VLMModel(ReasonerPipeline):
    """Config-instantiable ImaginaireModel for VLM training.

    Args:
        config:          VLMModelConfig (parallelism, compile, AC, precision,
                         policy, freeze, ema, deterministic).
        checkpoint:      root CheckpointConfig (load_path, load_from_object_store).
    """

    emits_exact_validation_stats: bool = ReasonerPipeline.emits_exact_validation_stats

    _legacy_reasoner_executor: ReasonerExecutor
    _legacy_reasoner_config: VLMModelConfig

    def __new__(cls, *args: object, **kwargs: object) -> "VLMModel":
        return reasoner.allocate_legacy_reasoner(cls)

    @property
    def config(self) -> VLMModelConfig:
        return self._legacy_reasoner_config

    @config.setter
    def config(self, value: VLMModelConfig) -> None:
        return reasoner.bind_legacy_reasoner_config(self, value)

    @property
    def _parity_probe_step(self) -> int:
        return self._legacy_reasoner_executor._parity_probe_step

    @_parity_probe_step.setter
    def _parity_probe_step(self, value: int) -> None:
        return setattr(self._legacy_reasoner_executor, "_parity_probe_step", value)

    @property
    def _loss_fn(self) -> partial:
        return self._legacy_reasoner_executor._loss_fn

    @_loss_fn.setter
    def _loss_fn(self, value: partial) -> None:
        return setattr(self._legacy_reasoner_executor, "_loss_fn", value)

    @property
    def context_parallel_data_window(self) -> bool:
        return self._legacy_reasoner_executor.context_parallel_data_window

    @context_parallel_data_window.setter
    def context_parallel_data_window(self, value: bool) -> None:
        return setattr(self._legacy_reasoner_executor, "context_parallel_data_window", value)

    @property
    def _weighted_ce_window_denominator(self) -> torch.Tensor | None:
        return self._legacy_reasoner_executor._weighted_ce_window_denominator

    @_weighted_ce_window_denominator.setter
    def _weighted_ce_window_denominator(self, value: torch.Tensor | None) -> None:
        return setattr(self._legacy_reasoner_executor, "_weighted_ce_window_denominator", value)

    @property
    def _weighted_ce_window_microbatches(self) -> int:
        return self._legacy_reasoner_executor._weighted_ce_window_microbatches

    @_weighted_ce_window_microbatches.setter
    def _weighted_ce_window_microbatches(self, value: int) -> None:
        return setattr(self._legacy_reasoner_executor, "_weighted_ce_window_microbatches", value)

    @property
    def _weighted_ce_window_plan(self) -> torch.Tensor | None:
        return self._legacy_reasoner_executor._weighted_ce_window_plan

    @_weighted_ce_window_plan.setter
    def _weighted_ce_window_plan(self, value: torch.Tensor | None) -> None:
        return setattr(self._legacy_reasoner_executor, "_weighted_ce_window_plan", value)

    @property
    def _weighted_ce_window_metrics(self) -> torch.Tensor | None:
        return self._legacy_reasoner_executor._weighted_ce_window_metrics

    @_weighted_ce_window_metrics.setter
    def _weighted_ce_window_metrics(self, value: torch.Tensor | None) -> None:
        return setattr(self._legacy_reasoner_executor, "_weighted_ce_window_metrics", value)

    @property
    def requires_accumulation_window(self) -> bool:
        return self._legacy_reasoner_executor.requires_accumulation_window

    @requires_accumulation_window.setter
    def requires_accumulation_window(self, value: bool) -> None:
        return setattr(self._legacy_reasoner_executor, "requires_accumulation_window", value)

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, nn.Parameter]]:
        return reasoner.named_parameters(self, prefix, recurse, remove_duplicate)

    def __init__(self, config: VLMModelConfig, checkpoint):
        return reasoner.initialize_legacy_reasoner(self, config, checkpoint)

    def _init_vlm(self, config: VLMModelConfig, checkpoint) -> None:
        """Initialize VLM without the legacy ModelRegistry (Phase 2+).

        Sequence (ordering is critical — do not reorder):
          a. Download HF weights from S3 to local cache.
          b. Meta-init HFModel (params on meta, buffers on CPU via include_buffers=False;
          c. Build ParallelDims + device mesh.
          d. Apply activation checkpointing, torch.compile and FSDP2 via parallelize() —
             meta tensors are NOT auto-materialized.
          e. Explicitly materialize meta tensors; move CPU buffers to CUDA.
          f. Tie output embedding → input embedding if tie_word_embeddings=True.
          g. Load pretrain weights into sharded CUDA tensors.
        """
        return reasoner._init_vlm(self, config, checkpoint)

    def on_train_start(self, memory_format) -> None:
        """Called by trainer after model.to("cuda"). No device move needed here."""
        return ReasonerExecutor.on_train_start(self._legacy_reasoner_executor, memory_format)

    def on_after_backward(self, iteration: int = 0) -> None:
        """Capture exact pre-clip gradients when deep parity probing is enabled."""
        return ReasonerExecutor.on_after_backward(self._legacy_reasoner_executor, iteration)

    def prepare_accumulation_window(self, batches: tuple[dict[str, Any], ...]) -> None:
        """Know the full CE denominator before mixing CE and auxiliary gradients.

        With G microbatches the objective is sum(N_g)/sum(D_g) + mean(A_g).
        CPU lookahead avoids a second full-model gradient buffer or retained graphs.
        Only the scalar denominators move to the device; batches remain on CPU.
        """
        return ReasonerExecutor.prepare_accumulation_window(self._legacy_reasoner_executor, batches)

    def on_before_optimizer_step(
        self,
        optimizer: torch.optim.Optimizer | OptimizersContainer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int,
    ) -> None:
        """Finish exact weighted-CE normalization over a gradient-accumulation window."""
        return ReasonerExecutor.on_before_optimizer_step(
            self._legacy_reasoner_executor, optimizer, scheduler, iteration
        )

    def on_before_zero_grad(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int,
    ) -> None:
        """Capture post-step parameters and optimizer state before gradients are cleared."""
        return ReasonerExecutor.on_before_zero_grad(self._legacy_reasoner_executor, optimizer, scheduler, iteration)

    def state_dict(
        self,
        destination: dict[str, Any] | None = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, Any]:
        """Optionally omit the immutable artifact-backed audio encoder."""
        return ReasonerPipeline.state_dict(self, destination, prefix, keep_vars)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> _IncompatibleKeys:
        """Restore trainable state while preserving an excluded encoder artifact."""
        return ReasonerPipeline.load_state_dict(self, state_dict, strict, assign)

    def init_optimizer_scheduler(self, optimizer_config, scheduler_config):
        """Build optimizer + scheduler from hydra-instantiated configs.

        Freeze was applied in ``__init__``; ``build_optimizer`` reads
        ``requires_grad`` off ``named_parameters``.

        Per-component LR multipliers (e.g. vision_encoder=0.1x in the legacy
        recipe) are not currently restored on this code path. Substring matching
        in ``_filter_params_grouped`` (``vfm/utils/optimizer.py:148-159``) would
        need correct substrings for Qwen3-VL param names (``model.visual.*``)
        — separate follow-up MR.
        """
        return ReasonerExecutor.init_optimizer_scheduler(
            self._legacy_reasoner_executor, optimizer_config, scheduler_config
        )

    def _set_moe_token_mask(self, attention_mask: torch.Tensor | None) -> None:
        """Tell the MoE blocks which rows of this step are real tokens.

        HF's sparse MoE block takes ``forward(hidden_states)`` and nothing else, so the
        patched forward reads the mask off the module instead; see
        ``moe_utils.set_hf_moe_token_mask``. Without it the padded rows are dispatched to
        experts and counted in the routing statistics, and the auxiliary loss trains the
        router to balance rows that carry no supervision — ``ignore_index`` keeps them out of
        the cross-entropy, not out of this.

        Publishing it unconditionally (rather than only when ``config.lbl.coeff`` is set) is
        deliberate: the mask also decides which rows the experts compute, so skipping it would
        leave the expert GEMMs padding-dependent even with the aux loss off.
        """
        return reasoner._set_moe_token_mask(self, attention_mask)

    def _moe_load_balancing_loss(self) -> torch.Tensor | None:
        """Build the MoE load-balancing auxiliary loss from this forward's routing stats.

        Returns ``None`` for a dense backbone or when ``config.lbl.coeff`` is unset. The
        statistics are published per layer by the decoder adapter and popped here;
        see ``moe_utils.collect_hf_moe_lbl_metadata`` for why popping matters.

        Router statistics are explicit outputs of compiled/checkpointed computation. A Python
        adapter publishes those outputs without detaching them, preserving their gradient
        connection while keeping publication outside backward recomputation.
        ``parallelize_vlm.apply_ac`` wraps blocks with ``ptd_checkpoint_wrapper``, whose
        ``checkpoint_impl`` defaults to ``CheckpointImpl.NO_REENTRANT``.

        Must be called OUTSIDE any compiled region: ``method="global"`` issues DP
        collectives, which torch.compile may reorder into a deadlock (see
        ``compute_load_balancing_loss``). ``training_step`` is eager, so that holds.

        Imports are local because the MoE modules pull in Triton kernels that the dense
        Qwen3-VL path must not require.
        """
        return ReasonerExecutor._moe_load_balancing_loss(self._legacy_reasoner_executor)

    def _prepare_true_packing(self, data: dict[str, Any]) -> None:
        """Prepare shared true-packed positions and model-family varlen metadata in place.

        Padded batches return immediately and continue using the current model-internal M-RoPE
        path. Packed batches are accepted only for the one backend/model combination whose
        block-diagonal attention and position parity are covered by this MR.
        """
        return ReasonerPipeline._prepare_true_packing(self, data)

    def training_step(self, data: dict, iteration: int) -> tuple[dict, torch.Tensor]:
        """forward → CE loss, plus the MoE load-balancing loss when ``config.lbl`` enables it.

        position_ids are intentionally NOT precomputed here: both the dense
        (Qwen3-VL) and MoE (Qwen3-VL-MoE) backbones derive multimodal-RoPE
        positions internally via their own ``get_rope_index`` when
        ``position_ids is None`` (their forward is monkey-patched — see
        ``hf_model`` / ``monkey_patch.patch_qwen3_vl_forward``). Relying on the
        model's built-in path keeps the native ``[3, B, N]`` mRoPE layout and
        avoids a redundant external reimplementation.

        ``attention_mask`` is forwarded rather than dropped. Under the ``cosmos`` attention
        implementation it changes nothing: ``hf_model`` registers that name in HF's
        ``ALL_ATTENTION_FUNCTIONS`` only, and ``masking_utils._preprocess_mask_arguments``
        returns no mask at all for an implementation absent from
        ``ALL_MASK_ATTENTION_FUNCTIONS``, so the adapter attends causally over the whole
        padded row — safe because ``custom_collate`` pads on the RIGHT and the pad rows are
        ``ignore_index`` in the labels.

        It is load-bearing for the sdpa / flash fallbacks (``policy.attn_implementation``).
        Those DO build a mask, and when ``attention_mask`` is None that same function reads
        the position ids as a packed batch (``find_packed_sequence_indices``: any step other
        than +1 starts a new sequence). Qwen3-VL's mRoPE temporal ids repeat across an
        image/video block, so every vision token would be taken for the start of a new
        sequence and attention would be severed at each one.

        It also reaches ``get_rope_index``, where it only keeps the scan from walking into
        the trailing pads: right padding puts the real tokens first, so their positions —
        and the loss — are the same either way. Left-padding would break that silently;
        ``unit_tests/test_monkey_patch.py`` pins it.
        """
        return ReasonerExecutor.training_step(self._legacy_reasoner_executor, data, iteration)

    @torch.no_grad()
    def validation_step(self, data: dict, iteration: int) -> tuple[dict, torch.Tensor]:
        """Required: VLM experiments enable validation by default (pre_exp01x.py:607).
        ImaginaireTrainer.validate() calls this — must not raise NotImplementedError.

        Like ``training_step``, position_ids are computed internally by the model and
        ``attention_mask`` is forwarded (see that method's notes).
        """
        return validation_step_core(self._legacy_reasoner_executor, data, iteration)

    def lbl_metadata(self) -> LBLMetadata | None:
        return reasoner.lbl_metadata(self)

    @torch.inference_mode()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """The computation graph for model inference.

        Args:
            *args: Whatever you decide to pass into the forward method.
            **kwargs: Keyword arguments are also possible.

        Return:
            Your model's output.
        """
        return reasoner.legacy_reasoner_forward(self, *args, **kwargs)
