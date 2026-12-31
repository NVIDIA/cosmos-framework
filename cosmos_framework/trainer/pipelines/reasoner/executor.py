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
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from cosmos_framework.configs.core import instantiate
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.contracts.training import IGNORE_INDEX, Qwen35CaptionLoss
from cosmos_framework.data.reasoner.cp_pack_ownership import (
    CP_PACK_PLACEHOLDER_KEY,
    CP_PACK_STEP_KEY,
    cp_pack_owner,
)
from cosmos_framework.data.reasoner.processors.uint8_pixels import (
    PIXEL_NORMALIZATION_SUFFIX,
    decode_pixel_normalization,
    normalize_pixel_rows,
)
from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEOutput
from cosmos_framework.model.reasoner.offline_kd import OfflineKDStatistics
from cosmos_framework.model.reasoner.parallel_spec import ContextParallelBatchPolicy
from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import CP_WINDOW_ROWS_SUFFIX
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
from cosmos_framework.trainer.pipelines.mot.batch_transport import (
    broadcast_prepared_batch,
    prepare_batch_transport,
)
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




_CP_PACK_PIXEL_KEYS: tuple[str, ...] = ("pixel_values", "pixel_values_videos")
_CP_PACK_TEMPLATE_SUFFIX = "_cp_pack_template"
# Largest pixel transfer of one owned-pack round: bounds the owner's device copy of its pack's pixels.
_CP_PACK_TRANSFER_BYTES = 4 * 2**30


def _scatter_owner_rows(
    rows: torch.Tensor | None,  # [sum(counts),D] on the owner's host, rank-major; None on other ranks
    counts: list[int],
    template: torch.Tensor,  # [0,D]
    group: dist.ProcessGroup,
    owner: int,
    cp_rank: int,
    device: torch.device,
) -> torch.Tensor:  # [counts[cp_rank],D]
    """Send each CP rank its block of the owner's rank-major rows, in rounds of bounded size.

    Every rank runs the same rounds: a round covers consecutive ranks whose blocks fit in
    ``_CP_PACK_TRANSFER_BYTES`` (at least one rank). The owner copies only that round's rows to the device.
    """
    cp_size = len(counts)
    width = template.shape[1]
    row_bytes = width * template.element_size()
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    if rows is not None and rows.shape[0] != offsets[-1]:
        raise ValueError(f"Owner holds {rows.shape[0]} pixel rows, its layout counts {offsets[-1]}")
    received = torch.empty((counts[cp_rank], width), dtype=template.dtype, device=device)  # [N_mine,D]
    empty = torch.empty((0, width), dtype=template.dtype, device=device)  # [0,D]
    start = 0
    while start < cp_size:
        end = start + 1
        while end < cp_size and (offsets[end + 1] - offsets[start]) * row_bytes <= _CP_PACK_TRANSFER_BYTES:
            end += 1
        input_splits = [0] * cp_size
        if rows is not None:
            chunk = rows[offsets[start] : offsets[end]].to(device, non_blocking=True)  # [N_round,D]
            input_splits[start:end] = counts[start:end]
        else:
            chunk = empty
        output_splits = [0] * cp_size
        if start <= cp_rank < end:
            output_splits[owner] = counts[cp_rank]
            output = received
        else:
            output = empty
        dist.all_to_all_single(
            output, chunk, output_split_sizes=output_splits, input_split_sizes=input_splits, group=group
        )
        # Free this round's device copy before the next round allocates its own.
        del chunk
        start = end
    return received


def _cp_enabled(executor: "ReasonerExecutor") -> bool:
    parallel_dims = executor.pipeline.parallel_dims
    return parallel_dims is not None and bool(parallel_dims.cp_enabled)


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

    def host_resident_batch_keys(self, batch: dict[str, Any]) -> tuple[str, ...]:
        """Keep an owned pack's pixels on the host: the executor sends each CP rank its rows at the pack's step."""
        if CP_PACK_STEP_KEY not in batch:
            return ()
        return tuple(key for key in batch if key in _CP_PACK_PIXEL_KEYS or key.endswith(CP_WINDOW_ROWS_SUFFIX))

    def prepare_fetched_batch(self, batch: dict[str, Any], *, phase: str = "Training") -> None:
        """Exchange an owned pack as soon as it is fetched, so every callback of the step sees the pack trained."""
        if _cp_enabled(self) and CP_PACK_STEP_KEY in batch:
            self._exchange_owned_pack(batch, phase=phase)

    def _exchange_owned_pack(self, data: dict[str, Any], *, phase: str = "Training") -> None:
        """Replace, in place, this rank's batch for a stream step with the pack of the step's owner.

        Under CP pack ownership (:mod:`cp_pack_ownership`) the loader gives the owner of stream step ``t``, CP rank
        ``t % C``, the pack, its pixel rows laid out rank by rank (``split_pack_media_for_cp_window``), and every
        other CP rank a placeholder. The owner broadcasts the text inputs, grids and frame plan, then sends each
        CP rank the pixel rows of the frames that rank encodes, in rounds of at most ``_CP_PACK_TRANSFER_BYTES``,
        so it never holds the whole pack's pixels on the device. Every rank then holds what span-local loading of
        the pack would have given it, so the model's input is unchanged. The batch is replaced in place so the
        step's callbacks see the pack that was trained.
        """
        parallel_dims = self.pipeline.parallel_dims
        cp_size = parallel_dims.cp_mesh.size()
        group = parallel_dims.cp_mesh.get_group()
        cp_rank = dist.get_rank(group)
        if cp_rank != dist.get_rank() % cp_size:
            # The loader names this rank's CP rank global rank % C.
            raise RuntimeError("CP pack ownership needs CP groups of consecutive global ranks")
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend(group) == dist.Backend.NCCL
            else torch.device("cpu")
        )
        step = int(data[CP_PACK_STEP_KEY])
        owner = cp_pack_owner(step, cp_size)
        misplaced = bool(data.get(CP_PACK_PLACEHOLDER_KEY, False)) == (cp_rank == owner)
        # Every rank of the group must be at the same step, with the pack at its owner, or they would wait on
        # different owners: check both together, so that every rank raises rather than one.
        checks = torch.tensor([step, -step, int(misplaced)], dtype=torch.int64, device=device)  # [3]
        dist.all_reduce(checks, op=dist.ReduceOp.MAX, group=group)
        latest, earliest, any_misplaced = int(checks[0]), -int(checks[1]), int(checks[2])
        if latest != earliest:
            raise RuntimeError(f"{phase}: the CP group is at stream steps {earliest}..{latest}, not one step")
        if any_misplaced:
            raise ValueError(
                f"{phase} step {step}: a CP rank holds a placeholder for a step it owns or a pack for a step it does "
                f"not own (the owner is CP rank {owner}); this rank holds "
                f"{'the pack' if not data.get(CP_PACK_PLACEHOLDER_KEY) else 'a placeholder'}"
            )
        prepared = None
        if cp_rank == owner:
            text = {key: value for key, value in data.items() if key not in _CP_PACK_PIXEL_KEYS}
            for key in _CP_PACK_PIXEL_KEYS:
                if key in data:
                    # An empty row of the right width and dtype; it travels in the transport header.
                    text[key + _CP_PACK_TEMPLATE_SUFFIX] = torch.empty(
                        (0, data[key].shape[1]), dtype=data[key].dtype
                    )  # [0,D]
            prepared = prepare_batch_transport(text)
        payload = broadcast_prepared_batch(prepared, group=group, group_src=owner)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected a dictionary owned-pack payload, got {type(payload).__name__}")
        for key in _CP_PACK_PIXEL_KEYS:
            template = payload.pop(key + _CP_PACK_TEMPLATE_SUFFIX, None)
            rows_tensor = payload.pop(key + CP_WINDOW_ROWS_SUFFIX, None)
            if template is None:
                continue
            if rows_tensor is None:
                raise ValueError(f"Owned pack has {key} without its per-rank row counts")
            counts = [int(count) for count in rows_tensor.tolist()]
            if len(counts) != cp_size:
                raise ValueError(f"Owned pack lays {key} out for {len(counts)} ranks, the CP group has {cp_size}")
            payload[key] = _scatter_owner_rows(
                data[key] if cp_rank == owner else None, counts, template, group, owner, cp_rank, device
            )
        # The step's pack is now complete on every rank: a later step function does not exchange it again.
        payload.pop(CP_PACK_STEP_KEY)
        data.clear()
        data.update(payload)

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
        # Under CP pack ownership only a step's owner holds its labels before the step's exchange, so the owner
        # counts the step's denominator once and the other CP ranks count zero; a replicated loader gives every CP
        # rank the labels, and each counts 1/CP of them.
        owned = [CP_PACK_STEP_KEY in batch for batch in batches]
        if any(owned) and not all(owned):
            raise ValueError("An accumulation window mixes CP pack ownership batches with replicated ones")
        denominators: list[torch.Tensor] = []
        for batch in batches:
            if batch.get(CP_PACK_PLACEHOLDER_KEY):
                denominators.append(torch.zeros(()))  # another CP rank owns this step and counts it
                continue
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
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled and not any(owned):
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
        if _cp_enabled(self) and CP_PACK_STEP_KEY in data:
            self._exchange_owned_pack(data)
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

        A batch from a loader under CP pack ownership is exchanged as in training.
        """
        if _cp_enabled(self) and CP_PACK_STEP_KEY in data:
            self._exchange_owned_pack(data, phase="Validation")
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


def _normalize_uint8_pixels(self: ReasonerExecutor, data: dict) -> None:
    """Normalize, in place, the uint8 pixel rows a loader kept on the host (``host_pixel_dtype="uint8"``).

    Each such key comes with its processor normalization (int32-encoded, so the low-precision callback leaves it
    exact); the rows become the processor's float32 values, rounded to the model's precision as the model would
    round them itself.
    """
    for key in [key for key in data if key.endswith(PIXEL_NORMALIZATION_SUFFIX)]:
        normalization = decode_pixel_normalization(data.pop(key))  # [2,C]
        pixel_key = key[: -len(PIXEL_NORMALIZATION_SUFFIX)]
        rows = data.get(pixel_key)
        if isinstance(rows, torch.Tensor) and rows.dtype == torch.uint8:
            data[pixel_key] = normalize_pixel_rows(rows, normalization, self.pipeline.precision)  # [N,D]
    for key in _CP_PACK_PIXEL_KEYS:
        rows = data.get(key)
        if isinstance(rows, torch.Tensor) and rows.dtype == torch.uint8:
            raise ValueError(
                f"{key} holds uint8 pixels without their normalization ({key}{PIXEL_NORMALIZATION_SUFFIX})"
            )


def _prepare_batch_and_labels(self: ReasonerExecutor, data: dict) -> tuple[dict, torch.Tensor]:
    """Return the model inputs and labels in the data producer's declared alignment."""
    _normalize_uint8_pixels(self, data)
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
