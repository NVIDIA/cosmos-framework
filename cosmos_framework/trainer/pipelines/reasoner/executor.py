# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""ReasonerExecutor: the training counterpart of ReasonerPipeline.

Owns the reasoner objective: weighted/plain cross-entropy, the global MoE load-balancing loss,
loss statistics, the gradient-accumulation window normalization state, optimizer/scheduler
construction over the HFModel parameter view, and the update hooks. It registers no
parameters. Input representation, forward execution and routing metadata go through
``self.pipeline``. Method bodies are those of the training half of ``VLMModel``.
"""

from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed.tensor import DTensor

from cosmos_framework.configs.core import instantiate
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.contracts.training import IGNORE_INDEX, Qwen35CaptionLoss
from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEOutput
from cosmos_framework.model.reasoner.offline_kd import OfflineKDStatistics
from cosmos_framework.model.reasoner.parallel_spec import ContextParallelBatchPolicy
from cosmos_framework.parallelism.vlm_context_parallel import (
    context_parallel_router_mean,
    prepare_context_parallel_batch,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.input_probe import (
    maybe_dump_forward_result,
    maybe_dump_gradients,
    maybe_dump_model_inputs,
    maybe_dump_post_optimizer,
)
from cosmos_framework.trainer.executor import Executor

from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
from cosmos_framework.trainer.pipelines.reasoner.config import ReasonerExecutorConfig
from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss
from cosmos_framework.trainer.pipelines.reasoner.losses import (
    TokenCrossEntropy,
    cross_entropy_loss,
    weighted_ce_denominator_from_labels,
    weighted_cross_entropy_loss,
)
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

if TYPE_CHECKING:
    from cosmos_framework.configs.base.defaults.reasoner_policy import VLMModelConfig




class ReasonerExecutor(Executor):
    pipeline: ReasonerPipeline
    config: "ReasonerExecutorConfig | VLMModelConfig"
    auxiliary_weighting: str
    _parity_probe_step: int
    _loss_fn: partial
    _weighted_ce_window_denominator: torch.Tensor | None
    _weighted_ce_window_microbatches: int

    def __init__(
        self,
        pipeline: ReasonerPipeline,
        config: "ReasonerExecutorConfig | VLMModelConfig",
        token_loss_fn: TokenCrossEntropy | None = None,
    ) -> None:
        # `config` is this executor's own objective configuration, independent of the pipeline's snapshot.
        super().__init__(pipeline, copy_owned_config(config))
        config = self.config
        self.auxiliary_weighting = getattr(config, "auxiliary_weighting", "microbatch_mean")
        if self.auxiliary_weighting not in {"microbatch_mean", "objective_weight"}:
            raise ValueError("Unknown auxiliary loss weighting")
        ReasonerExecutor.initialize_reasoner_probe(self)

        initialize_reasoner_loss(self, config, token_loss_fn)
        ReasonerExecutor.initialize_reasoner_window_state(self, config)

    def initialize_reasoner_probe(self: "ReasonerExecutor") -> None:
        self._parity_probe_step: int = 0

    def initialize_reasoner_window_state(
        self: "ReasonerExecutor", config: "ReasonerExecutorConfig | VLMModelConfig"
    ) -> None:
        self._weighted_ce_window_denominator: torch.Tensor | None = None
        self._weighted_ce_window_microbatches: int = 0
        self._weighted_ce_window_plan: torch.Tensor | None = None
        self._weighted_ce_window_metrics: torch.Tensor | None = None
        self.requires_accumulation_window = bool(
            self.pipeline._window_normalize_weighted_ce
            and self.pipeline.hf_config.model_type == "qwen3_vl_moe"
            and config.lbl.coeff is not None
        )

    def on_train_start(self, memory_format) -> None:
        """Called by trainer after model.to("cuda"). No device move needed here."""

    def on_after_backward(self, iteration: int = 0) -> None:
        """Capture exact pre-clip gradients when deep parity probing is enabled."""
        model = getattr(self.pipeline.model, "model", self.pipeline.model)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Reasoner parity probes require a parameter-owning nn.Module")
        maybe_dump_gradients(model, self._parity_probe_step, tag="native")

    def prepare_accumulation_window(self, batches: tuple[dict[str, Any], ...]) -> None:
        """Know the full CE denominator before mixing CE and auxiliary gradients.

        With G microbatches CE is sum(N_g)/sum(D_g). Auxiliary terms use either
        mean(A_g) or sum(D_g * A_g)/sum(D_g), as declared by auxiliary_weighting.
        CPU lookahead avoids a second full-model gradient buffer or retained graphs.
        Only the scalar denominators move to the device; batches remain on CPU.
        Objective-weighted auxiliary terms share CE's denominator, so their combined
        gradients are normalized after accumulation to preserve BF16 rounding order.
        """
        if not self.requires_accumulation_window or len(batches) < 2:
            raise ValueError("MoE accumulation lookahead requires an enabled objective and GAS > 1")
        if self._weighted_ce_window_plan is not None or self._weighted_ce_window_denominator is not None:
            raise RuntimeError("The preceding weighted-CE accumulation window has not finished")
        denominators: list[torch.Tensor] = []
        for batch in batches:
            labels = batch.get("labels")
            if not isinstance(labels, torch.Tensor):
                raise TypeError("MoE accumulation lookahead requires pretokenized CPU labels")
            boundaries = batch.get("packed_cu_seq_lens")
            if batch.get("true_packing") and not isinstance(boundaries, torch.Tensor):
                raise ValueError("Packed accumulation lookahead requires conversation boundaries")
            denominators.append(
                weighted_ce_denominator_from_labels(
                    labels, exponent=self.config.policy.weighted_ce_exponent, cu_seq_lens=boundaries
                )
            )
        plan = torch.stack(denominators).to(next(self.pipeline.parameters()).device)
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
            # The CP-aware loader replicates full labels, unlike fused CE's local targets.
            plan.div_(self.pipeline.parallel_dims.cp_mesh.size())
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(plan)
        self._weighted_ce_window_plan = plan

    def _data_parallel_workers(self) -> int:
        """The data-parallel degree that averaged the gradients, for objective-weighted windows.

        The objective-weighted window recovers the DP-mean numerator with this factor and
        re-normalizes once per window, so it must be the DP group size, not the world size.
        The plan is all-reduced over WORLD and divided by CP, which is consistent only for
        pure DP (+CP); other replication dimensions are refused until they are accounted for.
        """
        parallel_dims = self.pipeline.parallel_dims
        if parallel_dims is None:
            return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if getattr(parallel_dims, "cfgp_enabled", False) or getattr(parallel_dims, "lb_enabled", False):
            raise NotImplementedError(
                "Objective-weighted accumulation windows support data parallelism (with optional "
                "context parallelism) only"
            )
        dp_mesh = getattr(parallel_dims, "dp_mesh", None)
        if dp_mesh is None:
            return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        return int(dp_mesh.size())

    def on_before_optimizer_step(
        self,
        optimizer: torch.optim.Optimizer | OptimizersContainer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int,
    ) -> None:
        """Finish exact weighted-CE normalization over a gradient-accumulation window."""
        del scheduler, iteration
        if self._weighted_ce_window_denominator is None:
            return
        if self._weighted_ce_window_microbatches <= 0:
            raise RuntimeError("weighted-CE denominator exists without accumulated microbatches")
        if self._weighted_ce_window_plan is not None:
            if self._weighted_ce_window_microbatches != self._weighted_ce_window_plan.numel():
                raise RuntimeError("Optimizer step before the complete planned accumulation window")
            # With mean auxiliary weighting CE was scaled before backward; rescaling
            # the combined gradients would change the already normalized auxiliary term.
        # The legacy VLMModel shares this hook without running this executor's __init__.
        weighting = getattr(self, "auxiliary_weighting", "microbatch_mean")
        if self._weighted_ce_window_plan is None or weighting == "objective_weight":
            numerator = self._weighted_ce_window_microbatches
            if self._weighted_ce_window_plan is not None:
                numerator = self._data_parallel_workers()
            scale: torch.Tensor | float = numerator / self._weighted_ce_window_denominator.clamp(min=1)
            if weighting == "objective_weight":
                # A CUDA zero-dimensional tensor is cast to the gradient dtype by the multiply.
                # A Python scalar preserves opmath precision for BF16, as in posttrain.
                # The default microbatch_mean mode keeps the historical tensor scaling so
                # existing window-normalized recipes remain bitwise reproducible.
                scale = float(scale)
            optimizers = optimizer.optimizers if isinstance(optimizer, OptimizersContainer) else [optimizer]
            # One foreach multiply over the local shards instead of one DTensor ``mul_`` per gradient: the same
            # elementwise product, without a kernel launch and a DTensor dispatch per parameter, which took more
            # host time than the multiply itself on the GPU for a model with a few thousand gradients.
            with torch.no_grad():
                grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
                for inner_optimizer in optimizers:
                    for group in inner_optimizer.param_groups:
                        for parameter in group["params"]:
                            if parameter.grad is not None:
                                grad = parameter.grad  # [*parameter_shape]
                                grad = grad.to_local() if isinstance(grad, DTensor) else grad  # [*local_shape]
                                if grad.device.type == "cpu":
                                    # CPU foreach rounds BF16 differently from the historical scalar multiply.
                                    grad.mul_(scale)  # [*local_shape]
                                else:
                                    grads_by_dtype[grad.dtype].append(grad)
                for dtype, grads in grads_by_dtype.items():
                    # The fused foreach kernel takes a scale tensor only in the gradients' dtype; with another dtype
                    # it falls back to one kernel per gradient. On CUDA, casting first is what mul_ does to a 0-dim
                    # tensor, so CUDA gradients get the same bits; CPU kernels round a bf16 product differently.
                    torch._foreach_mul_(grads, scale.to(dtype) if isinstance(scale, torch.Tensor) else scale)
        self._weighted_ce_window_plan = None
        self._weighted_ce_window_denominator = None
        self._weighted_ce_window_microbatches = 0
        self._weighted_ce_window_metrics = None

    def on_before_zero_grad(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int,
    ) -> None:
        """Capture post-step parameters and optimizer state before gradients are cleared.

        Router statistics of a window that was not applied are discarded here; an applied
        window has already consumed them in ``on_after_optimizer_step``.
        """
        del scheduler, iteration
        model = getattr(self.pipeline.model, "model", self.pipeline.model)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Reasoner parity probes require a parameter-owning nn.Module")
        maybe_dump_post_optimizer(model, optimizer, self._parity_probe_step, tag="native")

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
        optimizer = instantiate(optimizer_config, model=self.pipeline.model)
        scheduler = instantiate(scheduler_config, optimizer=optimizer)
        return optimizer, scheduler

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
        if self.pipeline.hf_config.model_type != "qwen3_vl_moe":
            return None

        metadata = self.pipeline.lbl_metadata()
        if metadata is not None and self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
            # Recover each full sequence's router mean when CP shards have unequal
            # valid lengths (right padding). WORLD averaging then matches CP=1.
            metadata = metadata._replace(
                mean_router_prob_per_expert=context_parallel_router_mean(
                    metadata.mean_router_prob_per_expert,
                    metadata.num_tokens,
                    self.pipeline.parallel_dims.cp_mesh.get_group(),
                )
            )
        return compute_load_balancing_loss(
            metadata,
            coeff=self.config.lbl.coeff,
            method=self.config.lbl.method,
            device_mesh=self.pipeline.parallel_dims.dp_mesh if self.pipeline.parallel_dims is not None else None,
        )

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
        data, labels = _prepare_batch_and_labels(self, data)  # labels: [B,T]
        token_mask = data.get("context_parallel_token_mask", data.get("attention_mask"))
        self.pipeline._set_moe_token_mask(token_mask)

        maybe_dump_model_inputs(data, iteration, tag="native", labels=labels)
        self._parity_probe_step = iteration

        logits = self.pipeline.training_forward(data, labels, iteration)
        loss_kwargs: dict[str, Any] = {}
        if self.config.policy.use_weighted_ce:
            loss_kwargs = {
                "probe_step": iteration,
                "probe_tag": "native",
                "cu_seq_lens": data.get("cu_seq_lens_q"),
            }
        loss_result = (
            logits
            if isinstance(logits, (Qwen35CaptionLoss, FusedWeightedCEOutput))
            else self._loss_fn(logits, labels, return_stats=True, **loss_kwargs)
        )
        if not isinstance(loss_result, tuple):
            raise TypeError("training loss must return statistics when return_stats=True")
        loss, loss_stats = loss_result
        backward_loss: torch.Tensor
        if self.pipeline._window_normalize_weighted_ce:
            denominator = loss_stats.global_objective_denominator
            backward_loss = loss * denominator
            plan = self._weighted_ce_window_plan
            if plan is not None:
                index = self._weighted_ce_window_microbatches
                if index >= plan.numel() or not torch.isclose(denominator, plan[index], rtol=1e-5, atol=1e-5):
                    raise RuntimeError("Forward CE denominator differs from the CPU accumulation plan")
                # The trainer divides each backward loss by G. A shared denominator
                # can be applied after BF16 accumulation, matching the SFT reduction.
                if self.auxiliary_weighting == "microbatch_mean":
                    backward_loss = backward_loss * (plan.numel() / plan.sum().clamp(min=1))
            if self._weighted_ce_window_denominator is None:
                self._weighted_ce_window_denominator = denominator.detach().clone()
            else:
                self._weighted_ce_window_denominator.add_(denominator)
            self._weighted_ce_window_microbatches += 1
        else:
            backward_loss = loss

        ce_loss = loss.detach().clone()
        load_balancing_loss = self._moe_load_balancing_loss()
        if self._weighted_ce_window_plan is not None and load_balancing_loss is None:
            # The plan exists only for an enabled MoE objective. Without router metadata the
            # objective-weighted backward loss would keep its per-microbatch scale while the
            # optimizer hook still divides by the window denominator: a silent W/G error.
            raise RuntimeError(
                "Planned MoE accumulation window received no load-balancing loss; the pipeline must "
                "publish router metadata (from_model: routing_metadata) on every step"
            )
        if load_balancing_loss is not None:
            loss = loss + load_balancing_loss
            if self._weighted_ce_window_plan is not None:
                plan = self._weighted_ce_window_plan
                if self.auxiliary_weighting == "objective_weight":
                    workers = self._data_parallel_workers()
                    # Recover the DP-mean numerator before backward, as posttrain's
                    # TOKEN_SUM reduction does. Cancel the trainer's division by G
                    # before any BF16 leaf gradients are formed or accumulated.
                    backward_loss = loss * (loss_stats.global_objective_denominator / workers) * plan.numel()
                else:
                    backward_loss = backward_loss + load_balancing_loss
            elif self.pipeline._window_normalize_weighted_ce:
                if self._weighted_ce_window_microbatches != 1:
                    raise NotImplementedError(
                        "Without prepare_accumulation_window, window-normalized MoE CE requires "
                        "grad_accum_iter=1. Use the trainer's CPU lookahead for GAS > 1; rescaling "
                        "combined gradients would change the auxiliary objective."
                    )
                # The optimizer hook divides by this same denominator. Keep the
                # auxiliary coefficient unchanged for the supported single-step window.
                backward_loss = backward_loss + load_balancing_loss * loss_stats.global_objective_denominator.clamp(
                    min=1
                )
            else:
                backward_loss = backward_loss + load_balancing_loss
        if self._weighted_ce_window_plan is not None:
            plan = self._weighted_ce_window_plan
            auxiliary = torch.zeros_like(ce_loss) if load_balancing_loss is None else load_balancing_loss.detach()
            auxiliary_metric = (
                auxiliary * loss_stats.global_objective_denominator / plan.sum().clamp(min=1)
                if self.auxiliary_weighting == "objective_weight"
                else auxiliary / plan.numel()
            )
            metrics = torch.stack(
                (ce_loss * loss_stats.global_objective_denominator / plan.sum().clamp(min=1), auxiliary_metric)
            )
            if self._weighted_ce_window_metrics is None:
                self._weighted_ce_window_metrics = metrics
            else:
                self._weighted_ce_window_metrics.add_(metrics)
        if not isinstance(logits, (Qwen35CaptionLoss, FusedWeightedCEOutput)):
            # The fused path deliberately never creates vocabulary logits for a probe.
            maybe_dump_forward_result(logits, {"ce_loss": ce_loss, "total_loss": loss}, iteration, tag="native")

        # Callbacks accumulate these primitives on every microbatch and reduce over WORLD only at
        # logging cadence. With explicit window normalization they are the local ratio-of-sums
        # primitives. Otherwise the trained objective is the historical mean of independently
        # normalized microbatch/rank losses, so emit (loss, 1) and aggregate that exact mean rather
        # than silently logging a different exposure-weighted objective.
        if self.pipeline._window_normalize_weighted_ce:
            train_objective_numerator = loss_stats.objective_numerator
            train_objective_denominator = loss_stats.objective_denominator
        else:
            train_objective_numerator = loss.detach()
            train_objective_denominator = torch.ones_like(train_objective_numerator)
        output = {
            "loss": loss,
            "labels": labels,
            "train_objective_numerator": train_objective_numerator,
            "train_objective_denominator": train_objective_denominator,
            # Cosmos's status callback reports the unweighted token CE independently
            # of the optimized objective (weighted CE or MoE auxiliary terms).
            "loss_numerator": loss_stats.token_ce_sum,
            "loss_denominator": loss_stats.valid_token_count,
            "per_sample_token_ce_sum": loss_stats.per_sample_token_ce_sum,
            "per_sample_valid_token_count": loss_stats.per_sample_valid_token_count,
            "per_sample_objective_numerator": loss_stats.per_sample_objective_numerator,
            "per_sample_objective_weight": loss_stats.per_sample_objective_denominator,
            "global_objective_weight": loss_stats.global_objective_denominator,
        }
        if (
            self._weighted_ce_window_plan is not None
            and self._weighted_ce_window_microbatches == self._weighted_ce_window_plan.numel()
        ):
            # The official logger observes scalar "*loss" keys at optimizer boundaries.
            # Publish the complete window without changing legacy microbatch loss keys.
            assert self._weighted_ce_window_metrics is not None
            output["window_ce_loss"], output["window_aux_loss"] = self._weighted_ce_window_metrics.unbind()
            output["window_total_loss"] = self._weighted_ce_window_metrics.sum()
        if isinstance(loss_stats, OfflineKDStatistics):
            output["offline_kd_metric_sums"] = loss_stats.metric_sums  # Reduced by callbacks.offline_kd_metrics.
        if backward_loss is not loss:
            output["_backward_loss"] = backward_loss
        if load_balancing_loss is not None:
            # loss is the full objective once the aux term is on; report the two
            # components separately so a rising CE behind a falling total stays visible.
            output["ce_loss"] = ce_loss
            output["aux_loss"] = load_balancing_loss.detach()
        return output, loss

    @torch.no_grad()
    def validation_step(self, data: dict, iteration: int) -> tuple[dict, torch.Tensor]:
        """Required: VLM experiments enable validation by default (pre_exp01x.py:607).
        ImaginaireTrainer.validate() calls this — must not raise NotImplementedError.

        Like ``training_step``, position_ids are computed internally by the model and
        ``attention_mask`` is forwarded (see that method's notes).
        """
        return validation_step_core(self, data, iteration)


def initialize_reasoner_loss(
    self: ReasonerExecutor,
    config: "ReasonerExecutorConfig | VLMModelConfig",
    token_loss_fn: TokenCrossEntropy | None = None,
) -> None:
    # Logits-based CE remains CP-disabled. The configured fused path uses
    # CP-global sample weights and WORLD normalization, verified against CP=1.
    self.context_parallel_data_window: bool = False

    if config.policy.use_weighted_ce:
        log.info(f"Using weighted CE loss with exponent={config.policy.weighted_ce_exponent}")
        self._loss_fn = partial(
            weighted_cross_entropy_loss,
            exponent=config.policy.weighted_ce_exponent,
            loss_scaling_factor=1.0,
            ignore_index=IGNORE_INDEX,
            token_loss_fn=token_loss_fn,
        )
    else:
        if token_loss_fn is not None:
            raise ValueError("A token CE kernel requires the weighted-CE executor")
        self._loss_fn = partial(
            cross_entropy_loss,
            loss_scaling_factor=1.0,
            ignore_index=IGNORE_INDEX,
        )


def _prepare_batch_and_labels(self: ReasonerExecutor, data: dict) -> tuple[dict, torch.Tensor]:
    """Return the model inputs and labels in the data producer's declared alignment."""
    self.pipeline._prepare_true_packing(data)
    if "next_token_labels" in data:
        if "labels" in data:
            raise ValueError("A batch must supply either labels or next_token_labels")
        policy = self.pipeline.config.policy
        if (
            not policy.enable_fused_weighted_ce
            or policy.weighted_ce_exponent != 0
            or not (
                self.pipeline._window_normalize_weighted_ce
                or getattr(policy, "normalize_loss_per_local_microbatch", False)
            )
            or self.config.lbl.coeff is not None
        ):
            raise ValueError(
                "next_token_labels requires fused per-token CE (exponent=0), "
                "either accumulation-window normalization or normalize_loss_per_local_microbatch, and no auxiliary loss"
            )
        data["labels_are_next_token_targets"] = True
        data["labels"] = data.pop("next_token_labels")  # [B,T], ignored targets already masked
    if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
        cp_policy = self.pipeline.model.context_parallel_batch_policy
        assert isinstance(cp_policy, ContextParallelBatchPolicy)
        data = prepare_context_parallel_batch(data, self.pipeline.parallel_dims.cp_mesh.get_group(), policy=cp_policy)
    return data, data.pop("labels")  # [B,T]


def validation_step_core(self: ReasonerExecutor, data: dict, iteration: int) -> tuple[dict, torch.Tensor]:
    data, labels = _prepare_batch_and_labels(self, data)  # labels: [B,T]
    self.pipeline._set_moe_token_mask(data.get("context_parallel_token_mask", data.get("attention_mask")))
    logits = self.pipeline.validation_forward(data, labels)
    loss_kwargs: dict[str, Any] = {}
    if self.config.policy.use_weighted_ce:
        loss_kwargs["cu_seq_lens"] = data.get("cu_seq_lens_q")
    loss_result = (
        logits
        if isinstance(logits, (Qwen35CaptionLoss, FusedWeightedCEOutput))
        else self._loss_fn(logits, labels, return_stats=True, **loss_kwargs)
    )
    if not isinstance(loss_result, tuple):
        raise TypeError("validation loss must return (loss, LossStatistics) when return_stats=True")
    loss, stats = loss_result
    output: dict[str, torch.Tensor] = {
        "loss": loss,
        "labels": labels,
        "val_objective_numerator": stats.objective_numerator,
        "val_objective_denominator": stats.objective_denominator,
        "val_token_ce_sum": stats.token_ce_sum,
        "val_n_valid_tokens": stats.valid_token_count,
        "loss_numerator": stats.token_ce_sum,
        "loss_denominator": stats.valid_token_count,
        "per_sample_token_ce_sum": stats.per_sample_token_ce_sum,
        "per_sample_valid_token_count": stats.per_sample_valid_token_count,
        "per_sample_objective_numerator": stats.per_sample_objective_numerator,
        "per_sample_objective_weight": stats.per_sample_objective_denominator,
        "global_objective_weight": stats.global_objective_denominator,
    }
    return output, loss
