# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


import functools
import math
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_rope_utils import dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, is_torchdynamo_compiling
from transformers.utils.deprecation import deprecate_kwarg

from cosmos_framework.model.common.load_balancing_stats import LBLMetadata, compute_sample_lbl_stats
from cosmos_framework.model.reasoner.default_rope import (
    compute_default_rope_parameters,
    resolve_rope_init_fn,
)
from cosmos_framework.model.reasoner.qwen3_vl.utils import (
    create_causal_mask as _vendored_create_causal_mask,
)
from cosmos_framework.model.reasoner.qwen3_vl.utils import get_image_features as _get_image_features
from cosmos_framework.model.reasoner.qwen3_vl.utils import (
    get_placeholder_mask as _get_placeholder_mask,
)
from cosmos_framework.model.reasoner.qwen3_vl.utils import get_rope_index as _get_rope_index
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeConfig,
    Qwen3VLMoeTextConfig,
    Qwen3VLMoeVisionConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import create_text_experts

# Small additive constant to prevent log(0) in router entropy computation.
ENTROPY_EPSILON = 1e-9


# Avoid torch.combinations here: during FSDP/lazy init this module can be built
# under a meta-device context, and torch.combinations internally calls
# masked_select, which does not have a meta kernel.
def _make_coactivation_pairs(top_k: int, device: torch.device | str | None = None) -> torch.Tensor:
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    if target_device.type == "meta":
        target_device = torch.device("cpu")

    pairs = [(i, j) for i in range(top_k) for j in range(i + 1, top_k)]
    if not pairs:
        return torch.empty((0, 2), dtype=torch.long, device=target_device)
    return torch.tensor(pairs, dtype=torch.long, device=target_device)


@dataclass(frozen=True)
class AuxLossFreeLoadBalancingConfig:
    """Configuration for generation-tower aux-loss-free load balancing.

    Attributes:
        enabled: Enable the gradient-free expert-bias controller.
        update_speed: Per-step bias nudge applied via
            ``sign(average_load - expert_load)``.
        max_bias: Symmetric bias-magnitude limit. ``None`` disables clamping.
    """

    enabled: bool = False
    update_speed: float = 0.001
    max_bias: float | None = 0.5


@dataclass(frozen=True)
class CosineRouterConfig:
    """Configuration for routing in a sparse MoE block.

    Attributes:
        use_cosine_similarity: Use cosine-similarity logits instead of standard
            dot-product logits. Activation selection applies regardless of this
            setting.
        activation: Function applied to router logits. ``"softmax"`` produces a
            distribution across experts; ``"sigmoid"`` produces independent
            expert affinities.
        input_centering: Center router inputs using the current batch mean
            (``"batch_mean"``), a running EMA mean (``"ema"``), or no
            centering (``"none"``). Applies to both dot-product and cosine
            similarity.
        ema_momentum: Momentum used to update the input-centering EMA.
        clamp_temperature: Prevent the learned cosine-router temperature from
            exceeding its initialization value.
    """

    use_cosine_similarity: bool = False
    activation: str = "softmax"
    input_centering: str = "none"
    ema_momentum: float = 0.99
    clamp_temperature: bool = True


def _weighted_sum(values: torch.Tensor, token_weight: torch.Tensor | None) -> torch.Tensor:
    """Sum over rows, counting each row by ``token_weight``.  [N,...] -> [...]"""
    if token_weight is None:
        return values.sum(dim=0)
    weight = token_weight.to(values.dtype).reshape(-1, *([1] * (values.ndim - 1)))  # [N] or [N,1,...]
    return (values * weight).sum(dim=0)


def _weighted_mean(values: torch.Tensor, token_weight: torch.Tensor | None) -> torch.Tensor:
    """Mean over rows, counting each row by ``token_weight``.  [N,D] -> [1,D]"""
    if token_weight is None:
        return values.mean(dim=0, keepdim=True)  # [1,D]
    count = token_weight.to(values.dtype).sum().clamp_min(1.0)
    return (_weighted_sum(values, token_weight) / count).unsqueeze(0)  # [1,D]


class CosineRouter(nn.Module):
    """Router activation, input-centering, and optional cosine-similarity behavior."""

    def __init__(self, config: CosineRouterConfig, hidden_size: int) -> None:
        super().__init__()
        self.config: CosineRouterConfig = config
        self.use_cosine_similarity: bool = config.use_cosine_similarity
        self.activation: str = config.activation
        if self.activation not in {"softmax", "sigmoid"}:
            raise ValueError(f"Unsupported router activation: {self.activation!r}")
        self.input_centering: str = config.input_centering
        if self.input_centering not in {"batch_mean", "ema", "none"}:
            raise ValueError(f"Unsupported router input centering: {self.input_centering!r}")
        self.ema_momentum: float = config.ema_momentum
        self.clamp_temperature: bool = config.clamp_temperature
        self.hidden_size: int = hidden_size
        self.initial_log_temperature: float = self.log_temperature_init(hidden_size)

        if self.use_cosine_similarity:
            self.log_temperature = nn.Parameter(
                torch.full((hidden_size,), self.initial_log_temperature, dtype=torch.float32)
            )  # [D]
        self._init_input_centering_buffers()

    @staticmethod
    def log_temperature_init(hidden_size: int) -> float:
        """Return ``log(sqrt(hidden_size))`` for pretrained-router warm starts."""
        return 0.5 * math.log(hidden_size)

    def _init_input_centering_buffers(self, buffer_device: torch.device | None = None) -> None:
        """Initialize persistent and per-step EMA input-centering buffers."""
        if self.input_centering != "ema":
            return

        # Persistent EMA estimate restored from checkpoints.
        self.register_buffer(
            "router_bias",
            torch.zeros(self.hidden_size, dtype=torch.float32, device=buffer_device),  # [D]
        )
        # Per-step accumulators are temporary and intentionally omitted from checkpoints.
        self.register_buffer(
            "router_bias_sum",
            torch.zeros(self.hidden_size, dtype=torch.float32, device=buffer_device),  # [D]
            persistent=False,
        )
        self.register_buffer(
            "router_bias_count",
            torch.zeros(1, dtype=torch.float32, device=buffer_device),  # [1]
            persistent=False,
        )

    def forward(
        self, hidden_states: torch.Tensor, gate: nn.Linear, token_weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute standard or cosine router logits.  [N,D] -> [N,E]

        ``token_weight`` [N] is how much each row counts toward the input-centering
        statistics: pass zeros for padding rows so they do not move the mean this router
        subtracts. ``None`` counts every row, which is what an unpadded stream wants.
        """
        x = hidden_states.to(torch.float32)  # [N,D]
        if self.input_centering == "ema":
            if self.training:
                with torch.no_grad():
                    contribution = x.detach() if token_weight is None else x.detach() * token_weight.unsqueeze(1)
                    router_bias_delta = contribution.sum(dim=0)  # [D]
                    self.router_bias_sum.add_(router_bias_delta)  # [D]
                    self.router_bias_count.add_(x.shape[0] if token_weight is None else token_weight.sum())  # [1]
            x = x - self.router_bias  # [N,D]
        elif self.input_centering == "batch_mean" and x.shape[0] > 1:
            x = x - _weighted_mean(x, token_weight)  # [N,D]

        if not self.use_cosine_similarity:
            return gate(x.to(hidden_states.dtype))  # [N,E]

        x = F.normalize(x, dim=-1)  # [N,D]
        log_temperature = self.log_temperature  # [D]
        if self.clamp_temperature:
            log_temperature = log_temperature.clamp(max=self.initial_log_temperature)  # [D]
        temperature = log_temperature.exp().to(torch.float32)  # [D]
        gate_weight = F.normalize(gate.weight.to(torch.float32), dim=-1)  # [E,D]
        x = x * temperature  # [N,D]
        router_logits = F.linear(x, gate_weight)  # [N,E]
        return router_logits.to(hidden_states.dtype)  # [N,E]

    def get_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """Apply the configured activation to router logits.  [N,E] -> [N,E]"""
        if self.activation == "sigmoid":
            return torch.sigmoid(router_logits.to(torch.float32))  # [N,E]
        return F.softmax(router_logits, dim=-1, dtype=torch.float32)  # [N,E]

    @staticmethod
    def normalize_scores(scores: torch.Tensor) -> torch.Tensor:
        """Normalize independent router scores into a probability distribution.  [N,E] -> [N,E]"""
        score_sums = scores.sum(dim=-1, keepdim=True)  # [N,1]
        normalized_scores = scores / score_sums.clamp_min(torch.finfo(scores.dtype).tiny)  # [N,E]
        uniform_scores = torch.full_like(scores, 1.0 / scores.shape[-1])  # [N,E]
        return torch.where(score_sums > 0, normalized_scores, uniform_scores)  # [N,E]

    def apply_selection_bias(
        self,
        router_logits: torch.Tensor,
        router_scores: torch.Tensor,
        expert_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Add loss-free expert bias in the activation-appropriate selection space."""
        if self.activation == "sigmoid":
            return router_scores + expert_bias.unsqueeze(0)  # [N,E]
        return router_logits + expert_bias.unsqueeze(0)  # [N,E]

    def init_weights(self, buffer_device: torch.device | None) -> None:
        """Reset router parameters and buffers."""
        if self.use_cosine_similarity:
            with torch.no_grad():
                self.log_temperature.fill_(self.initial_log_temperature)  # [D]
        self._init_input_centering_buffers(buffer_device=buffer_device)


class SharedExpert(nn.Module):
    """Always-on SwiGLU expert added to the sparse routed output."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        if intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be positive, got {intermediate_size}")

        self.intermediate_size: int = intermediate_size
        self.act_fn: Callable[[torch.Tensor], torch.Tensor] = ACT2FN[hidden_act]
        self.gate_up_proj: nn.Linear = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down_proj: nn.Linear = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the shared expert. [N,D] -> [N,D]"""
        gate_up = self.gate_up_proj(hidden_states)  # [N,2I]
        gate, up = gate_up.chunk(2, dim=-1)  # 2x [N,I]
        hidden_states = self.act_fn(gate) * up  # [N,I]
        return self.down_proj(hidden_states)  # [N,D]

    def init_weights(self, std: float) -> None:
        """Initialize as a zero-output residual branch."""
        nn.init.normal_(self.gate_up_proj.weight, mean=0.0, std=std)
        nn.init.zeros_(self.down_proj.weight)


@use_kernel_forward_from_hub("RMSNorm")
class Qwen3VLMoeTextRMSNorm(nn.Module):
    # Opt-in per instance: multiply by the weight in float32 and round to the input dtype once. Off by default,
    # which keeps the Qwen3-VL rounding before the multiply. Only this class's own forward reads the flag;
    # a hub kernel installed by Transformers' kernelize() would not.
    fp32_affine: bool = False

    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen3VLMoeTextRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.fp32_affine:
            return (self.weight.to(torch.float32) * hidden_states).to(input_dtype)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def _weighted_expert_counts(
    expert_indices: torch.Tensor, num_experts: int, token_weight: torch.Tensor | None
) -> torch.Tensor:
    """Tokens routed to each expert, counting each token by ``token_weight``.  [N,K] -> int32 [E]

    The weighted form is a scatter rather than a histogram because it has to skip padding
    rows without selecting them out: an index-select would make the count's shape depend on
    how many rows are real, which is exactly the data-dependent shape the padded MoE path
    exists to avoid. ``token_weight`` is a 0/1 mask, so integer accumulation loses nothing,
    and the dtype is not free to change: this count reaches a Triton kernel that uses it as
    a loop bound, which has to be an integer.
    """
    if token_weight is None:
        # histc takes integers on CUDA but not on CPU, where it dispatches to the histogram
        # kernel and raises `"histogram_cpu" not implemented for 'Int'`. Both come back as
        # int32 so the caller sees one dtype regardless of device.
        histc_input = (
            expert_indices.float() if expert_indices.device.type == "cpu" else expert_indices.to(dtype=torch.int32)
        )  # [N*K]
        return torch.histc(
            histc_input.view(-1),
            bins=num_experts,
            min=0,
            max=num_experts - 1,
        ).to(dtype=torch.int32)  # int32 [E]
    weights = token_weight.unsqueeze(1).expand_as(expert_indices).reshape(-1).to(torch.int32)  # [N*K]
    counts = torch.zeros(num_experts, dtype=torch.int32, device=expert_indices.device)  # [E]
    return counts.scatter_add_(0, expert_indices.reshape(-1).to(torch.int64), weights)  # int32 [E]


def run_shared_expert(
    shared_expert: SharedExpert,
    hidden_states: torch.Tensor,  # [N,hidden_size]
) -> torch.Tensor:  # [N,hidden_size]
    """The shared expert's forward, as a function of the module that ``torch.compile`` can capture.

    Under expert parallelism the MoE block is not compiled whole, so the shared expert compiles on its
    own (see ``parallelism.strategies.mot.apply_compile``). Compiling this function rather than wrapping
    the module keeps the parameter names: DION2 recognizes the shared expert's fused gate/up weight by
    its name (``...shared_expert.gate_up_proj.weight``), which a compiled-module wrapper would change.
    """
    return shared_expert(hidden_states)  # [N,hidden_size]


class MoERouting(NamedTuple):
    """The routing of one MoE call, as :func:`route_tokens` returns it (one tensor per field)."""

    hidden_states: torch.Tensor  # [N,D] the input, padding rows zeroed
    token_weight: torch.Tensor | None  # [N] fp32 0/1 real-token weight, None without a mask
    routing_probabilities: torch.Tensor  # [N,E] clean routing distribution (monitoring, LBL)
    natural_indices: torch.Tensor  # [N,K] the gate's own top-k (LBL counts)
    expert_indices: torch.Tensor  # [N,K] the dispatch selection
    expert_weights: torch.Tensor  # [N,K] combine weights, in the hidden dtype, zero on padding rows
    num_tokens_per_expert: torch.Tensor  # int32 [E] dispatch counts
    lbl_metadata: LBLMetadata  # load-balancing statistics, from the gate-natural selection


def route_tokens(
    block: "Qwen3VLMoeTextSparseMoeBlock",
    hidden_states: torch.Tensor,  # [N,hidden_size]
    token_mask: torch.Tensor | None,  # [N]
    sample_ids: torch.Tensor | None = None,  # [N]
    num_samples: int | None = None,
) -> MoERouting:
    """Mask the padding, run the router and pick each token's experts, with their weights and counts.

    It also computes the load-balancing metadata (``sample_ids`` and ``num_samples`` are as in
    ``Qwen3VLMoeTextSparseMoeBlock.forward``). The MoE callback statistics and the bias controller's
    dispatch counts are accumulated separately, by :func:`record_routing_stats`, so an activation-checkpoint
    recompute runs this same function, and under compilation the same compiled graph, as its forward.

    Everything ``Qwen3VLMoeTextSparseMoeBlock.forward`` does apart from the experts, as one function of
    tensors that ``torch.compile`` can capture whole (``fullgraph=True``): under expert parallelism the
    block forward cannot be compiled whole, because the EP transport's dispatch and combine are not
    traceable, so this region is compiled on its own (see ``parallelism.strategies.mot.apply_compile``).
    It takes the block as an argument rather than being a bound method, so a compiled copy held by a
    deep-copied block still routes with that block's own weights.
    """
    token_weight = None if token_mask is None else token_mask.to(torch.float32)  # [num_tokens]
    if token_mask is not None:
        # Padding rows are zeroed before anything reads them, so a non-finite value left in the
        # padding by an upstream masked attention cannot reach the router or the experts. A
        # select rather than a multiply because multiplying by zero would propagate it, both
        # forwards and into the expert gradients.
        hidden_states = torch.where(
            token_mask.unsqueeze(1), hidden_states, hidden_states.new_zeros(())
        )  # [num_tokens,hidden_size]

    router_logits = block.cosine_router(hidden_states, block.gate, token_weight)  # [num_tokens,num_experts]
    # Clean router scores. For sigmoid routing these are independent expert
    # affinities, while softmax routing produces a probability distribution.
    routing_scores = block.cosine_router.get_scores(router_logits)  # [num_tokens,num_experts]
    # Monitoring and LBL require a probability distribution. Normalizing sigmoid scores
    # softmax takes the existing path unchanged for backward compatibility.
    if block.cosine_router.activation == "sigmoid":
        routing_probabilities = block.cosine_router.normalize_scores(routing_scores)  # [num_tokens,num_experts]
    else:
        routing_probabilities = routing_scores  # [num_tokens,num_experts]

    # Noisy top-k gating: only the expert *selection* (and the combine
    # weights over the selected experts) sees the noise. Monitoring and LBL
    # always use the clean routing_probabilities above.
    if block.noisy_gating and block.training:
        noise_std = torch.nn.functional.softplus(block.gate_noise(hidden_states))  # [num_tokens,num_experts]
        selection_logits = router_logits + torch.randn_like(router_logits) * noise_std  # [num_tokens,num_experts]
        selection_scores = block.cosine_router.get_scores(selection_logits)  # [num_tokens,num_experts]
    else:
        selection_logits = router_logits  # [num_tokens,num_experts]
        selection_scores = routing_scores  # [num_tokens,num_experts]

    # Gate-natural top-k: the selection the gate makes on its own. It is the
    # dispatch selection when bias correction is off, and is always used as
    # the load-balancing-loss count (LBL must see the natural distribution it
    # is trying to push toward uniform, not the bias-balanced one).
    natural_weights, natural_indices = torch.topk(
        selection_scores, block.top_k, dim=-1
    )  # [num_tokens,top_k], [num_tokens,top_k]

    expert_indices, expert_weights = block.select_experts(
        selection_logits, selection_scores, natural_indices, natural_weights
    )  # [num_tokens,top_k], [num_tokens,top_k]
    # The experts weight an fp32 SwiGLU with these, so they stay fp32 rather than rounding to the activation dtype.
    if token_weight is not None:
        # A zero combine weight is the implementation-independent half of making a padding row
        # inert: it contributes nothing to ``routed_out`` and no gradient to the experts it was
        # nominally dispatched to, whether or not the experts skip its compute.
        expert_weights = expert_weights * token_weight.unsqueeze(1).to(expert_weights.dtype)

    # The dispatch histogram, which the experts also read as the map from an expert to its
    # slots in the sorted order. It therefore counts exactly the rows that reach the GEMM:
    # every row when there is no mask, and the real rows only when there is, because the
    # experts route the padding to a sentinel group they never compute.
    num_tokens_per_expert = _weighted_expert_counts(
        expert_indices, block.num_experts, token_weight
    )  # int32 [num_experts]

    # LBL count: always the gate-natural selection. A dispatch that differs from it (bias
    # correction, or any ``select_experts`` override) would artificially satisfy LBL while the
    # unbiased routing mass stays concentrated, so LBL is fed the natural counts instead. When
    # the dispatch IS the natural selection (the plain path returns ``natural_indices`` itself)
    # ``num_tokens_per_expert`` already is that count. The identity test is decided while tracing,
    # where it holds exactly when it holds eagerly.
    if expert_indices is natural_indices:
        num_tokens_per_expert_lbl = num_tokens_per_expert  # int32 [num_experts]
    else:
        num_tokens_per_expert_lbl = _weighted_expert_counts(
            natural_indices, block.num_experts, token_weight
        )  # int32 [num_experts]

    num_real_tokens = (
        # torch.full, not torch.tensor: a pageable H2D copy synchronizes the stream (see native.py).
        torch.full((1,), hidden_states.shape[0], dtype=torch.int64, device=hidden_states.device)
        if token_weight is None
        else token_weight.sum().to(torch.int64).reshape(1)
    )  # [1]

    # Compute the average normalized routing probability per expert.
    # Sigmoid affinities are normalized across experts for this LBL term.
    mean_router_prob_per_expert = _weighted_mean(routing_probabilities, token_weight).squeeze(0)  # [num_experts]

    num_tokens_per_expert_lbl = num_tokens_per_expert_lbl.to(dtype=torch.int64)  # [num_experts]

    sample_num_tokens_per_expert = None
    sample_num_tokens = None
    sample_router_prob_sum_per_expert = None
    if sample_ids is not None:
        assert num_samples is not None
        if token_mask is not None:
            # Route padding to the extra sample bucket that compute_sample_lbl_stats discards.
            #
            # Load-bearing, despite looking redundant: the packer already stamps padding rows
            # with sample id ``N`` (``runtime._pad_sample_ids``), and ``num_samples``
            # is ``N + 1`` because ``unified_mot._get_local_sample_ids`` counts the padded
            # layout's segments. So ``N`` is a bucket compute_sample_lbl_stats *keeps*, and
            # only this re-route moves the padding out to the sentinel it discards. Drop it
            # and every padded pack contributes its padding as an extra pseudo-sample with a
            # non-zero token count, which the loss's ``sample_num_tokens > 0`` mask then fails
            # to filter.
            sample_ids = torch.where(
                token_mask,
                sample_ids,
                sample_ids.new_full((), num_samples),
            )  # [num_tokens]
        (
            sample_num_tokens_per_expert,
            sample_num_tokens,
            sample_router_prob_sum_per_expert,
        ) = compute_sample_lbl_stats(
            routing_probabilities,
            natural_indices,
            sample_ids,
            num_samples,
        )

    lbl_metadata = LBLMetadata(
        num_tokens_per_expert=num_tokens_per_expert_lbl,
        num_tokens=num_real_tokens,
        mean_router_prob_per_expert=mean_router_prob_per_expert,
        top_k=torch.full((1,), block.top_k, dtype=torch.int64, device=hidden_states.device),  # [1]
        sample_num_tokens_per_expert=sample_num_tokens_per_expert,
        sample_num_tokens=sample_num_tokens,
        sample_router_prob_sum_per_expert=sample_router_prob_sum_per_expert,
    )

    return MoERouting(
        hidden_states=hidden_states,
        token_weight=token_weight,
        routing_probabilities=routing_probabilities,
        natural_indices=natural_indices,
        expert_indices=expert_indices,
        expert_weights=expert_weights,
        num_tokens_per_expert=num_tokens_per_expert,
        lbl_metadata=lbl_metadata,
    )


def record_routing_stats(block: "Qwen3VLMoeTextSparseMoeBlock", routing: MoERouting) -> None:
    """Accumulate one training forward's MoE callback statistics and the bias controller's dispatch counts.

    The block calls it once per original training forward (see ``_records_routing_stats``), never in an
    activation-checkpoint recompute, which would add the same counts again. It is kept out of
    :func:`route_tokens` so that the routing the recompute repeats is the forward's own function: under
    expert parallelism both are compiled regions, and a routing graph specialized on whether it records
    would make the recompute run a graph, and tune its kernels, for the first time inside selective
    activation checkpointing, which rejects the ops that tuning issues. Callback statistics are
    training-only monitoring, so eval never records them.
    """
    with torch.no_grad():
        dispatch_counts = routing.num_tokens_per_expert.to(dtype=torch.int64)  # [num_experts]
        block._update_moe_callback_stats(
            num_tokens_per_expert=dispatch_counts,
            num_tokens=routing.lbl_metadata.num_tokens,
            routing_probabilities=routing.routing_probabilities,
            expert_indices=routing.expert_indices,
            token_weight=routing.token_weight,
        )
        # Accumulate the actual (bias-balanced) dispatch counts that drive
        # the bias controller toward an even load.
        if block.aux_loss_free_load_balancing_config.enabled:
            block.tokens_per_expert.add_(dispatch_counts.to(block.tokens_per_expert.dtype))


class Qwen3VLMoeTextSparseMoeBlock(nn.Module):
    # ``route_tokens``, or its compiled form under expert parallelism (``parallelism.strategies.mot.apply_compile``).
    _route_fn: Callable[
        ["Qwen3VLMoeTextSparseMoeBlock", torch.Tensor, torch.Tensor | None, torch.Tensor | None, int | None],
        MoERouting,
    ]
    # ``record_routing_stats``, or its compiled form under expert parallelism.
    _record_stats_fn: Callable[["Qwen3VLMoeTextSparseMoeBlock", MoERouting], None]
    # ``run_shared_expert``, or its compiled form under expert parallelism.
    _shared_expert_fn: Callable[[SharedExpert, torch.Tensor], torch.Tensor]
    # Compiled one by one around the experts under expert parallelism (``ExpertParallelRegionCompiler``).
    _ep_compiled_regions: tuple[str, ...] = ("_route_fn", "_record_stats_fn", "_shared_expert_fn")

    def __init__(
        self,
        config: Qwen3VLMoeTextConfig,
        noisy_gating: bool = False,
        cosine_router_config: CosineRouterConfig | None = None,
        aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig | None = None,
        enable_shared_expert: bool = False,
        shared_expert_intermediate_scale: int = 1,
        top_k: int | None = None,
    ) -> None:
        load_balancing_config = aux_loss_free_load_balancing_config or AuxLossFreeLoadBalancingConfig()
        super().__init__()
        assert not (noisy_gating and load_balancing_config.enabled), (
            "Noisy gating and aux-loss-free load balancing cannot be enabled at the same time."
        )
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        # Override config.num_experts_per_tok for this block only. This changes routing,
        # not expert weight shapes, so existing checkpoints remain compatible.
        self.top_k = config.num_experts_per_tok if top_k is None else top_k
        assert 1 <= self.top_k <= self.num_experts, f"top_k must be in [1, {self.num_experts}], got {self.top_k}."
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        # Aux-loss-free load balancing (gen tower only). A
        # gradient-free per-expert bias is added to the top-k SELECTION score. It is
        # updated by a sign-based controller in update_bias() driven from the
        # trainer's on_before_optimizer_step hook. ``expert_bias`` is persistent
        # so it is saved to / restored from checkpoints; ``tokens_per_expert`` is
        # a transient per-step accumulator and is not persisted.
        self.aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig = load_balancing_config
        if self.aux_loss_free_load_balancing_config.enabled:
            self.register_buffer("expert_bias", torch.zeros(self.num_experts))
            self.register_buffer(
                "tokens_per_expert",
                torch.zeros(self.num_experts),
                persistent=False,
            )
        # Noisy top-k gating (Shazeer 2017): a second projection produces a
        # per-token, per-expert noise magnitude. During training the top-k
        # selection is made on clean_logits + N(0,1) * softplus(gate_noise(x)),
        # which keeps under-used experts in play and fights routing collapse.
        # Gen-tower only; the und tower constructs this block with
        # noisy_gating=False so it has no gate_noise parameter.
        self.noisy_gating = noisy_gating
        if noisy_gating:
            self.gate_noise = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # Cosine similarity (gen-tower only). Replaces the raw dot-product logits
        # x·W_e with a cosine similarity between the optionally centered,
        # L2-normalized router input and the L2-normalized gate rows, scaled by a
        # learnable temperature. This targets three pathologies measured in the
        # gen tower's router:
        #   1. token-constant component of the router input — removed when input
        #      centering is configured;
        #   2. low / inconsistent logit magnitude (gate-gain erosion under weight
        #      decay) — removed by normalizing the input to unit norm and folding
        #      all scale into the learnable temperature;
        #   3. gate-row-norm dominance — removed by normalizing each
        #      gate row, so selection depends on direction only.
        self.cosine_router: CosineRouter = CosineRouter(
            config=cosine_router_config or CosineRouterConfig(),
            hidden_size=config.hidden_size,
        )
        # Shared expert is gen-tower only. Its zero-initialized output projection
        # preserves the pretrained warm start while allowing an always-on FFN path
        # to learn alongside the sparse experts.
        self.shared_expert: SharedExpert | None = None
        if enable_shared_expert:
            self.shared_expert = SharedExpert(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size * shared_expert_intermediate_scale,
                hidden_act=config.hidden_act,
            )
        self.experts = create_text_experts(config, top_k=self.top_k)
        self._route_fn = route_tokens
        self._record_stats_fn = record_routing_stats
        self._shared_expert_fn = run_shared_expert

        # ── Heatmap tracking ──────────────────────────────────────────────────────
        # Token counts read and reset by ExpertHeatmap on its own schedule.
        # persistent=False so these are never saved to checkpoints.
        self.register_buffer(
            "total_tokens_per_expert",
            torch.zeros(config.num_experts, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "total_tokens",
            torch.zeros(1, dtype=torch.int64),
            persistent=False,
        )

        # ── Stability tracking ───────────────────────────────────────────────────
        # Separate token-count buffers owned and reset by MoEStabilityCallback,
        # so it is fully independent of ExpertHeatmap's reset cycle.
        self.register_buffer(
            "stability_tokens_per_expert",
            torch.zeros(config.num_experts, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "stability_total_tokens",
            torch.zeros(1, dtype=torch.int64),
            persistent=False,
        )
        # Sum of per-token router entropy H = -sum(p_i * log p_i) across all tokens
        # seen since the last reset. Divided by stability_total_tokens in the
        # callback to get the mean entropy, then normalized by log(N) for [0, 1].
        # float64 to avoid precision loss when accumulating over many steps.
        self.register_buffer(
            "sum_token_entropy",
            torch.zeros(1, dtype=torch.float64),
            persistent=False,
        )
        # Sum of per-token soft-effective-experts exp(H(p_t)) across all tokens
        # seen since the last reset. Divided by stability_total_tokens in the
        # callback to get mean_t exp(H(p_t)), the average per-token perplexity
        # of the router. Note: this is NOT exp of the mean entropy — by Jensen,
        # mean_t exp(H_t) >= exp(mean_t H_t), and the difference matters when
        # per-token entropies are heterogeneous (e.g. mix of sharp and broad
        # router distributions). Owned and reset by MoEStabilityCallback.
        # float64 to avoid precision loss when accumulating over many steps.
        self.register_buffer(
            "sum_per_token_soft_eff",
            torch.zeros(1, dtype=torch.float64),
            persistent=False,
        )
        # Soft marginal usage P[e] = mean_t g[t, e], consumed and reset by
        # MoEStabilityCallback. Keep this separate from hard top-k dispatch counts.
        self.register_buffer(
            "sum_router_prob_per_expert",
            torch.zeros(config.num_experts, dtype=torch.float64),
            persistent=False,
        )

        # ── Specialization tracking ───────────────────────────────────────────────
        # N×N symmetric matrix counting how often each expert pair (i, j) appears
        # together in the top-K selection for the same token. Only the upper triangle
        # (i < j) is written; read and reset by MoESpecializationCallback.
        self.register_buffer(
            "coactivation_counts",
            torch.zeros(config.num_experts, config.num_experts, dtype=torch.int64),
            persistent=False,
        )
        # Precomputed C(top_k, 2) slot-index pairs used by the co-activation counting
        # kernel in forward(). Registered as a buffer so it moves to the correct device
        # with the module; persistent=False since it's derived from config constants.
        self.register_buffer(
            "_coact_pairs",
            _make_coactivation_pairs(self.top_k),
            persistent=False,
        )

    def _update_moe_callback_stats(
        self,
        num_tokens_per_expert: torch.Tensor,
        num_tokens: torch.Tensor,
        routing_probabilities: torch.Tensor,
        expert_indices: torch.Tensor,
        token_weight: torch.Tensor | None = None,
    ) -> None:
        # ``token_weight`` [num_tokens] zeroes out the padding rows of a padded stream, so every
        # statistic below describes real tokens only. The counts arrive already weighted.
        # ── Heatmap + stability buffers ──────────────────────────────────────
        # Accumulate into both buffer sets so each callback can reset independently.
        self.total_tokens_per_expert.add_(num_tokens_per_expert)
        self.total_tokens.add_(num_tokens)
        self.stability_tokens_per_expert.add_(num_tokens_per_expert)
        self.stability_total_tokens.add_(num_tokens)

        # Per-token router entropy H_t = -sum_i p_i * log(p_i).
        # Summed (not meaned) so the callback can normalize by any window length.
        # 1e-9 prevents log(0) for near-zero probabilities.
        token_entropy = -torch.sum(
            routing_probabilities * torch.log(routing_probabilities + ENTROPY_EPSILON), dim=-1
        )  # [num_tokens]
        self.sum_token_entropy.add_(_weighted_sum(token_entropy, token_weight).to(torch.float64))
        # Per-token soft effective experts = exp(H(p_t)), bounded in [1, N].
        # We accumulate the sum here (not the mean) so the callback can compute
        # mean_t exp(H_t) over any reset window. Kept separate from
        # sum_token_entropy because exp(mean H) != mean exp(H) in general.
        self.sum_per_token_soft_eff.add_(_weighted_sum(token_entropy.exp(), token_weight).to(torch.float64))
        self.sum_router_prob_per_expert.add_(_weighted_sum(routing_probabilities, token_weight).to(torch.float64))

        # ── Co-activation counting ────────────────────────────────────────────
        # For every ordered pair (k1, k2) of top-K slots with k1 < k2, find the
        # expert assigned to each slot and increment coactivation_counts[i, j]
        # where i = min(expert_k1, expert_k2), j = max(...) to keep counts in the
        # upper triangle only (avoids double-counting the pair).
        # Vectorized over all C(K,2) pairs in one scatter_add_ call to avoid
        # C(K,2) separate kernel launches (28 for top_k=8).
        # _coact_pairs: [C(K,2), 2] — precomputed slot index pairs (k1, k2) with k1 < k2
        e1 = expert_indices[:, self._coact_pairs[:, 0]]  # [num_tokens, C(K,2)]
        e2 = expert_indices[:, self._coact_pairs[:, 1]]  # [num_tokens, C(K,2)]
        lo = torch.minimum(e1, e2)
        hi = torch.maximum(e1, e2)
        flat_idx = (lo * self.num_experts + hi).to(torch.int64)  # [num_tokens, C(K,2)]
        flat_counts = torch.zeros(
            self.num_experts * self.num_experts,
            dtype=self.coactivation_counts.dtype,
            device=self.coactivation_counts.device,
        )
        # scatter_add_ requires the index and the source to agree in rank, so both are
        # flattened before either is built.
        flat_idx = flat_idx.reshape(-1)  # [num_tokens*C(K,2)]
        if token_weight is None:
            pair_counts = torch.ones_like(flat_idx, dtype=flat_counts.dtype)  # [num_tokens*C(K,2)]
        else:
            # Each token's weight once per slot pair, in flat_idx's row-major order.
            pair_counts = token_weight.to(flat_counts.dtype).repeat_interleave(e1.shape[1])  # [num_tokens*C(K,2)]
        flat_counts.scatter_add_(0, flat_idx, pair_counts)
        self.coactivation_counts.view(-1).add_(flat_counts)

    def select_experts(
        self,
        selection_logits: torch.Tensor,  # [N,num_experts]
        selection_scores: torch.Tensor,  # [N,num_experts]
        natural_indices: torch.Tensor,  # [N,top_k]
        natural_weights: torch.Tensor,  # [N,top_k]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The dispatch selection: the experts each token is sent to and their combine weights.

        This is the one seam of the forward that decides WHICH experts a token reaches; an
        integration that must route differently (a subclass, or a method bound on the instance at
        adaptation time) overrides this and nothing else. The load-balancing statistics never see
        its result: they count the gate-natural selection, which ``forward`` computes before calling
        here and passes in so the plain path pays for one top-k.

        Args:
            selection_logits: (num_tokens, num_experts) router logits the selection is made on
                (noised under noisy gating, otherwise the clean logits).
            selection_scores: (num_tokens, num_experts) the activated ``selection_logits``.
            natural_indices: (num_tokens, top_k) the gate's own top-k over ``selection_scores``.
            natural_weights: (num_tokens, top_k) the ``selection_scores`` at ``natural_indices``.

        Returns:
            torch.Tensor: (num_tokens, top_k) int64 expert ids, the dispatch.
            torch.Tensor: (num_tokens, top_k) combine weights, normalized over the row, in the
                score dtype.
        """
        if self.aux_loss_free_load_balancing_config.enabled:
            # Aux-loss-free load balancing changes selection only. DeepSeek-style
            # Sigmoid routing adds bias to independent activated scores. Softmax
            # scores are compressed and coupled by sum-to-one normalization, so
            # bias is applied in logit space  to avoid disproportionate rank
            # jumps.
            biased_selection_scores = self.cosine_router.apply_selection_bias(
                router_logits=selection_logits,
                router_scores=selection_scores,
                expert_bias=self.expert_bias.detach(),
            )  # [num_tokens,num_experts]
            _, expert_indices = torch.topk(
                biased_selection_scores, self.top_k, dim=-1
            )  # [num_tokens,top_k], [num_tokens,top_k]
            expert_weights = selection_scores.gather(1, expert_indices)  # [num_tokens,top_k]
        else:
            expert_indices = natural_indices  # [num_tokens,top_k]
            expert_weights = natural_weights  # [num_tokens,top_k]

        if self.cosine_router.activation == "sigmoid":
            expert_weights = self.cosine_router.normalize_scores(expert_weights)  # [num_tokens,top_k]
        else:
            expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)  # [num_tokens,top_k]
        return expert_indices, expert_weights

    def forward(
        self,
        hidden_states: torch.Tensor,  # [N,hidden_size]
        token_mask: torch.Tensor | None = None,  # [N]
        sample_ids: torch.Tensor | None = None,  # [N]
        num_samples: int | None = None,
    ) -> tuple[torch.Tensor, LBLMetadata]:
        """
        This function performs the MoE computation, including routing, dispatch, GEMMs and combine.
        The dispatch selection (which experts a token reaches, with what combine weights) is
        ``select_experts``; everything else here is routing statistics, dispatch and combine.

        Args:
            hidden_states (torch.Tensor): (num_tokens, hidden_size)
            token_mask (torch.Tensor | None): (num_tokens) boolean mask, false on the rows that are
                padding rather than real tokens. Padding rows keep their place in every tensor, so
                no shape here depends on how many rows are real, but they are zeroed on the way in,
                given a zero combine weight, left out of every routing statistic, and routed to a
                sentinel group the experts skip. They therefore cost no expert compute and
                influence neither the output, nor the gradients, nor the load balancing. ``None``
                treats every row as a real token.
            sample_ids (torch.Tensor | None): (num_tokens) sample assignment for each token.
            num_samples (int | None): Number of LBL buckets to retain, which is one *more* than
                the pack's real sample count: callers pass the padded layout's segment count
                (``N`` real samples plus the pad segment), so bucket ``N`` is retained and stays
                empty while index ``num_samples`` = ``N + 1`` serves as the discarded sentinel
                this method drains masked rows into.

        Returns:
            torch.Tensor: (num_tokens, hidden_size)
                - routed_out: Output of the MoE computation.
            LBLMetadata: Load balancing loss metadata.
        """
        assert hidden_states.ndim == 2, "hidden_states must be of shape (num_tokens, hidden_size)"
        routing = self._route_fn(self, hidden_states, token_mask, sample_ids, num_samples)
        if self._records_routing_stats():
            self._record_stats_fn(self, routing)

        # The shared expert runs before the experts, so that under expert parallelism its work is queued ahead of
        # the token dispatch and overlaps the exchange, instead of waiting for the combine.
        shared_out = (
            None if self.shared_expert is None else self._shared_expert_fn(self.shared_expert, routing.hidden_states)
        )  # [num_tokens,hidden_size] or None
        routed_out = self.experts(
            hidden_states=routing.hidden_states,
            topk_scores=routing.expert_weights,
            expert_indices=routing.expert_indices,
            num_tokens_per_expert=routing.num_tokens_per_expert,
            token_mask=token_mask,
        )  # [num_tokens,hidden_size]

        if shared_out is not None:
            routed_out = routed_out + shared_out  # [num_tokens,hidden_size]

        return routed_out, routing.lbl_metadata

    def _records_routing_stats(self) -> bool:
        """Whether this forward should accumulate the routing statistics: once per training forward.

        A non-reentrant activation checkpoint recomputes the block's forward during backward. The
        statistics are accumulated after ``route_tokens``, ahead of the expert compute the recompute
        needs, so the recompute would add the same counts a second time (to the callback monitors and
        to the bias controller's dispatch counts). Eagerly, a forward that runs inside the autograd
        engine is such a recompute, and records nothing. When Dynamo traces this forward (the whole
        decoder block, including its checkpoint, compiled as one graph), the buffer updates are applied
        once per call of the compiled forward, and the backward graph's recompute does not repeat them.
        """
        if not self.training:
            return False
        if torch.compiler.is_compiling():
            return True
        return torch._C._current_graph_task_id() == -1

    def get_total_tokens_per_expert(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            total_tokens = self.total_tokens_per_expert.detach().clone()
            if reset:
                self.total_tokens_per_expert.zero_()
            return total_tokens

    def get_total_tokens(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            total_tokens = self.total_tokens.detach().clone()
            if reset:
                self.total_tokens.zero_()
            return total_tokens

    def get_stability_tokens_per_expert(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            val = self.stability_tokens_per_expert.detach().clone()
            if reset:
                self.stability_tokens_per_expert.zero_()
            return val

    def get_stability_total_tokens(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            val = self.stability_total_tokens.detach().clone()
            if reset:
                self.stability_total_tokens.zero_()
            return val

    def get_sum_token_entropy(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            val = self.sum_token_entropy.detach().clone()
            if reset:
                self.sum_token_entropy.zero_()
            return val

    def get_sum_per_token_soft_eff(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            val = self.sum_per_token_soft_eff.detach().clone()
            if reset:
                self.sum_per_token_soft_eff.zero_()
            return val

    def get_sum_router_prob_per_expert(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            val = self.sum_router_prob_per_expert.detach().clone()
            if reset:
                self.sum_router_prob_per_expert.zero_()
            return val

    def get_coactivation_counts(self, reset: bool = True) -> torch.Tensor:
        with torch.no_grad():
            val = self.coactivation_counts.detach().clone()
            if reset:
                self.coactivation_counts.zero_()
            return val

    def init_weights(self, buffer_device: torch.device | None = None):
        self.register_buffer(
            "total_tokens_per_expert",
            torch.zeros(self.num_experts, dtype=torch.int64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "total_tokens",
            torch.zeros(1, dtype=torch.int64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "stability_tokens_per_expert",
            torch.zeros(self.num_experts, dtype=torch.int64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "stability_total_tokens",
            torch.zeros(1, dtype=torch.int64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "sum_token_entropy",
            torch.zeros(1, dtype=torch.float64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "sum_per_token_soft_eff",
            torch.zeros(1, dtype=torch.float64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "sum_router_prob_per_expert",
            torch.zeros(self.num_experts, dtype=torch.float64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "coactivation_counts",
            torch.zeros(self.num_experts, self.num_experts, dtype=torch.int64, device=buffer_device),
            persistent=False,
        )
        self.register_buffer(
            "_coact_pairs",
            _make_coactivation_pairs(self.top_k, device=buffer_device),
            persistent=False,
        )
        if self.aux_loss_free_load_balancing_config.enabled:
            self.register_buffer(
                "expert_bias",
                torch.zeros(self.num_experts, device=buffer_device),
            )
            self.register_buffer(
                "tokens_per_expert",
                torch.zeros(self.num_experts, device=buffer_device),
                persistent=False,
            )

        if hasattr(self.config, "initializer_range"):
            std = self.config.initializer_range
        else:
            std = getattr(self.config.get_text_config(), "initializer_range", 0.02)

        nn.init.normal_(self.gate.weight, mean=0.0, std=std)
        nn.init.normal_(self.experts.gate_up_proj, mean=0.0, std=std)
        nn.init.normal_(self.experts.down_proj, mean=0.0, std=std)
        if self.noisy_gating:
            # Zero-init so the initial per-expert noise std is softplus(0)=ln(2)
            # uniformly, giving symmetric exploration before gate_noise learns.
            nn.init.zeros_(self.gate_noise.weight)
        self.cosine_router.init_weights(buffer_device=buffer_device)
        if self.shared_expert is not None:
            self.shared_expert.init_weights(std=std)


class Qwen3VLMoeTextMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class Qwen3VLMoeTextRotaryEmbedding(nn.Module):
    # Transformers 5 ``_init_weights`` falls back to this when its registry has no "default".
    compute_default_rope_parameters = staticmethod(compute_default_rope_parameters)

    def __init__(self, config: Qwen3VLMoeTextConfig):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", "default")
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.mrope_section = config.rope_scaling.get("mrope_section", [24, 20, 20])

        self.config = config
        self.rope_init_fn = resolve_rope_init_fn(self.rope_type)

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, buffer_device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THTHWHTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        assert self.inv_freq.dtype == torch.float32, f"inv_freq must be float32, but got {self.inv_freq.dtype}"
        assert position_ids.dtype in [torch.long, torch.float32], (
            f"position_ids must be long or float32, but got {position_ids.dtype}"
        )

        # In contrast to other models, Qwen3VLMoe has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)  # [3,B,N]
        inv_freq_expanded = self.inv_freq[None, None, :, None].expand(
            3, position_ids.shape[1], -1, 1
        )  # [3,B,head_dim//2,1]
        position_ids_expanded = position_ids[:, :, None, :]  # [3,B,1,N]

        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)  # [3,B,N,head_dim//2]
        freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)  # [B,N,head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [B,N,head_dim]
        cos = emb.cos() * self.attention_scaling  # [B,N,head_dim]
        sin = emb.sin() * self.attention_scaling  # [B,N,head_dim]

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )  # [B,num_kv_heads,n_rep,N,head_dim]
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)  # [B,num_heads,N,head_dim]


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,  # [B,num_heads,N,head_dim]
    key: torch.Tensor,  # [B,num_kv_heads,N,head_dim]
    value: torch.Tensor,  # [B,num_kv_heads,N,head_dim]
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)  # [B,num_heads,N,head_dim]
    value_states = repeat_kv(value, module.num_key_value_groups)  # [B,num_heads,N,head_dim]

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling  # [B,num_heads,N,N]
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask  # [B,num_heads,N,N]

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)  # [B,num_heads,N,N]
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)  # [B,num_heads,N,head_dim]
    attn_output = attn_output.transpose(1, 2).contiguous()  # [B,N,num_heads,head_dim]

    return attn_output, attn_weights


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)  # [B,1,N,head_dim]
    sin = sin.unsqueeze(unsqueeze_dim)  # [B,1,N,head_dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)  # [B,num_heads,N,head_dim]
    k_embed = (k * cos) + (rotate_half(k) * sin)  # [B,num_kv_heads,N,head_dim]
    return q_embed, k_embed


class Qwen3VLMoeTextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3VLMoeTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3VLMoeTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3VLMoeTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # thus post q_norm does not need reshape

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(
            1, 2
        )  # [B,num_heads,N,head_dim]
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(
            1, 2
        )  # [B,num_kv_heads,N,head_dim]
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)  # [B,num_kv_heads,N,head_dim]

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        # query_states: [B,num_heads,N,head_dim], key_states: [B,num_kv_heads,N,head_dim]

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        # attn_output: [B,N,num_heads,head_dim]

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()  # [B,N,hidden_size]
        attn_output = self.o_proj(attn_output)  # [B,N,hidden_size]
        return attn_output, attn_weights


class Qwen3VLMoeTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3VLMoeTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen3VLMoeTextAttention(config, layer_idx)

        if (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = Qwen3VLMoeTextSparseMoeBlock(config)
        else:
            self.mlp = Qwen3VLMoeTextMLP(config)

        self.input_layernorm = Qwen3VLMoeTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3VLMoeTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.FloatTensor:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch * seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, sequence_length)` where padding elements are indicated by 0.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_router_logits (`bool`, *optional*):
                Whether or not to return the logits of all the routers. They are useful for computing the router loss,
                and should not be returned during inference.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_values (`Cache`, *optional*): cached past key and value projection states
            cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
                Indices depicting the position of the input sequence tokens in the sequence.
            position_embeddings (`tuple[torch.FloatTensor, torch.FloatTensor]`, *optional*):
                Tuple containing the cosine and sine positional embeddings of shape `(batch_size, seq_len, head_dim)`,
                with `head_dim` being the embedding dimension of each attention head.
            kwargs (`dict`, *optional*):
                Arbitrary kwargs to be ignored, used for FSDP and other methods that injects code
                into the model

        Returns:
            torch.Tensor: (batch_size * seq_len, hidden_size)
        """
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3VLMoePreTrainedModel(PreTrainedModel):
    config: Qwen3VLMoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3VLMoeTextDecoderLayer", "Qwen3VLMoeVisionBlock"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = False  # MoE models don't work with torch.compile (`torch.where(condition)` not supported)
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3VLMoeTextDecoderLayer,
        "attentions": Qwen3VLMoeTextAttention,
    }

    def _init_weights(self, module: nn.Module, buffer_device: torch.device | None):
        """Initialize the weights."""
        super()._init_weights(module)

        if isinstance(
            module,
            (
                Qwen3VLMoeTextSparseMoeBlock,
                Qwen3VLMoeTextRotaryEmbedding,
                Qwen3VLMoeVisionRotaryEmbedding,
            ),
        ):
            module.init_weights(buffer_device=buffer_device)

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        self.apply(functools.partial(self._init_weights, buffer_device=buffer_device))


class Qwen3VLMoeVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3VLMoeVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:  # hidden_states: [N_patches,in_channels*temporal_patch_size*patch_size*patch_size]
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )  # [N_patches,in_channels,temporal_patch_size,patch_size,patch_size]
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(
            -1, self.embed_dim
        )  # [N_patches,embed_dim]
        return hidden_states


class Qwen3VLMoeVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float, device=buffer_device) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)  # [seqlen]
        freqs = torch.outer(seq, self.inv_freq)  # [seqlen,dim//2]
        return freqs  # [seqlen,dim//2]


class Qwen3VLMoeVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3VLMoeVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [N_patches,hidden_size] (before merge)
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(
            -1, self.hidden_size
        )  # [N_merged,merged_hidden_size]
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))  # [N_merged,out_hidden_size]
        return x


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,  # [N,num_heads,head_dim]
    k: torch.Tensor,  # [N,num_heads,head_dim]
    cos: torch.Tensor,  # [N,head_dim]
    sin: torch.Tensor,  # [N,head_dim]
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()  # [N,1,head_dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)  # [N,num_heads,head_dim]
    k_embed = (k * cos) + (rotate_half(k) * sin)  # [N,num_heads,head_dim]
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


class Qwen3VLMoeVisionAttention(nn.Module):
    def __init__(self, config: Qwen3VLMoeVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        # query_states, key_states, value_states: [N,num_heads,head_dim]
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
        # query_states, key_states: [N,num_heads,head_dim]

        query_states = query_states.transpose(0, 1).unsqueeze(0)  # [1,num_heads,N,head_dim]
        key_states = key_states.transpose(0, 1).unsqueeze(0)  # [1,num_heads,N,head_dim]
        value_states = value_states.transpose(0, 1).unsqueeze(0)  # [1,num_heads,N,head_dim]

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        if self.config._attn_implementation == "flash_attention_2":
            # Flash Attention 2: Use cu_seqlens for variable length attention
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            # Other implementations: Process each chunk separately
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)  # [1,N,num_heads,head_dim]

        attn_output = attn_output.reshape(seq_length, -1).contiguous()  # [N,hidden_size]
        attn_output = self.proj(attn_output)  # [N,hidden_size]
        return attn_output


class Qwen3VLMoeVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLMoeVisionAttention(config=config)
        self.mlp = Qwen3VLMoeVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3VLMoeVisionModel(Qwen3VLMoePreTrainedModel):
    config: Qwen3VLMoeVisionConfig
    _no_split_modules = ["Qwen3VLMoeVisionBlock"]

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3VLMoeVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3VLMoeVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([Qwen3VLMoeVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3VLMoeVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLMoeVisionPatchMerger(
                    config=config,
                    use_postshuffle_norm=True,
                )
                for _ in range(len(config.deepstack_visual_indexes))
            ]
        )

        self.gradient_checkpointing = False

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        merge_size = self.spatial_merge_size

        max_hw = int(grid_thw[:, 1:].max().item())
        freq_table = self.rotary_pos_emb(max_hw)  # [max_hw,head_dim//4]
        device = freq_table.device

        total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)  # [total_tokens,2]

        offset = 0
        for num_frames, height, width in grid_thw:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)  # block row indices
            block_cols = torch.arange(merged_w, device=device)  # block col indices
            intra_row = torch.arange(merge_size, device=device)  # intra-block row offsets
            intra_col = torch.arange(merge_size, device=device)  # intra-block col offsets

            # Compute full-resolution positions
            row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)  # [H*W]
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)  # [H*W]

            coords = torch.stack((row_idx, col_idx), dim=-1)  # [H*W,2]

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)  # [T*H*W,2]

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        embeddings = freq_table[pos_ids]  # [total_tokens,2,head_dim//4]
        embeddings = embeddings.flatten(1)  # [total_tokens,head_dim//2]
        return embeddings

    def fast_pos_embed_interpolate(self, grid_thw):
        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]

        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)

            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=self.pos_embed.weight.device)  # [4,total_patches]
        weight_tensor = torch.tensor(
            weight_list, dtype=self.pos_embed.weight.dtype, device=self.pos_embed.weight.device
        )  # [4,total_patches]
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]  # [4,total_patches,hidden_size]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]  # [total_patches,hidden_size]

        patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

        patch_pos_embeds_permute = []
        merge_size = self.config.spatial_merge_size
        for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            pos_embed = pos_embed.repeat(t, 1)  # [T*H*W,hidden_size]
            pos_embed = (
                pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
                # [T,H//merge,merge,W//merge,merge,hidden_size]
                .permute(0, 1, 3, 2, 4, 5)
                # [T,H//merge,W//merge,merge,merge,hidden_size]
                .flatten(0, 4)
                # [T*H//merge*W//merge*merge*merge,hidden_size] = [T*H*W,hidden_size]
            )
            patch_pos_embeds_permute.append(pos_embed)
        patch_pos_embeds = torch.cat(patch_pos_embeds_permute)  # [total_patches,hidden_size]
        return patch_pos_embeds

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states)  # [total_patches,embed_dim]

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)  # [total_patches,hidden_size]
        hidden_states = hidden_states + pos_embeds  # [total_patches,hidden_size]

        rotary_pos_emb = self.rot_pos_emb(grid_thw)  # [total_patches,head_dim//2]

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)  # [total_patches,hidden_size]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)  # [total_patches,head_dim//2]
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)  # [total_patches,head_dim]
        position_embeddings = (emb.cos(), emb.sin())  # 2x [total_patches,head_dim]

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            # Select dtype based on the following factors:
            #  - FA2 requires that cu_seqlens_q must have dtype int32
            #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
            # See https://github.com/huggingface/transformers/pull/34852 for more information
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)

        return hidden_states, deepstack_feature_lists


def use_vendored_causal_mask() -> None:
    """Build ``Qwen3VLMoeTextModel`` masks with the vendored dense Qwen3-VL helper (default off).

    By default this module calls ``transformers.masking_utils.create_causal_mask``. Transformers 5 renamed
    that helper's ``input_embeds`` argument and dropped ``cache_position``, so the call below raises there.
    After this switch the module calls ``qwen3_vl.utils.create_causal_mask`` instead, which has the exact
    keyword contract used here: a 4-D mask passes through, a backend other than ``eager`` gets ``None``,
    and ``eager`` gets the causal mask with the 2-D padding mask applied. Unlike the Transformers helper it
    derives no packed-sequence mask from ``position_ids`` and builds no backend-specific SDPA/flash mask.

    The switch rebinds this module's global, so it is process-wide; calling it again is a no-op.
    """
    global create_causal_mask
    create_causal_mask = _vendored_create_causal_mask


class Qwen3VLMoeTextModel(Qwen3VLMoePreTrainedModel):
    config: Qwen3VLMoeTextConfig
    _no_split_modules = ["Qwen3VLMoeTextDecoderLayer"]

    def __init__(self, config: Qwen3VLMoeTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3VLMoeTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3VLMoeTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3VLMoeTextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # args for deepstack
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        r"""
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            The mask of the visual positions.
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            The deepstack visual embeddings. The shape is (num_layers, visual_seqlen, embed_dim).
            The feature is extracted from the different visual encoder layers, and fed to the decoder
            hidden states. It's from the paper DeepStack(https://arxiv.org/abs/2406.04334).
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    def _deepstack_process(
        self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor
    ):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states


@dataclass
class Qwen3VLMoeCausalLMOutputWithPast(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
        Language modeling loss (for next-token prediction).
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
        Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
    past_key_values (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

        Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `past_key_values` input) to speed up sequential decoding.
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    aux_loss: Optional[torch.FloatTensor] = None
    # The final layer's states. This stack collects no PER-LAYER states -- the text model
    # returns only its last -- so `hidden_states` above stays None and a consumer that needs
    # the final state, such as a value head, reads it here under the usual HF name.
    last_hidden_state: Optional[torch.FloatTensor] = None


@dataclass
class Qwen3VLMoeModelOutputWithPast(ModelOutput):
    r"""
    past_key_values (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

        Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `past_key_values` input) to speed up sequential decoding.
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
    """

    last_hidden_state: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None


class Qwen3VLMoeModel(Qwen3VLMoePreTrainedModel):
    base_model_prefix = ""
    _checkpoint_conversion_mapping = {}
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    config: Qwen3VLMoeConfig
    _no_split_modules = ["Qwen3VLMoeTextDecoderLayer", "Qwen3VLMoeVisionBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.visual = Qwen3VLMoeVisionModel._from_config(config.vision_config)
        self.language_model = Qwen3VLMoeTextModel._from_config(config.text_config)
        self.rope_deltas = None  # cache rope_deltas here

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        self.language_model = decoder

    def get_decoder(self):
        return self.language_model

    def get_rope_index(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _get_rope_index(self, input_ids, image_grid_thw, video_grid_thw, attention_mask)

    def get_video_features(
        self, pixel_values_videos: torch.FloatTensor, video_grid_thw: Optional[torch.LongTensor] = None
    ):
        """
        Encodes videos into continuous embeddings that can be forwarded to the language model. The deepstack visual features are also returned.

        Args:
            pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input videos.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
        """
        # Same implementation as for images
        return _get_image_features(self, pixel_values_videos, video_grid_thw)

    def get_image_features(self, pixel_values: torch.FloatTensor, image_grid_thw: Optional[torch.LongTensor] = None):
        """
        Encodes images into continuous embeddings that can be forwarded to the language model. The deepstack visual features are also returned.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input images.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
        """
        return _get_image_features(self, pixel_values, image_grid_thw)

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        image_features: Optional[torch.FloatTensor] = None,
        video_features: Optional[torch.FloatTensor] = None,
    ):
        return _get_placeholder_mask(self, input_ids, inputs_embeds, image_features, video_features)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen3VLMoeModelOutputWithPast]:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            # aggregate visual_pos_masks and deepstack_visual_embeds
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            attention_mask_tensor = (
                attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device) if cache_position is not None else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)  # [N]
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)  # [B,N]
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)  # [B,N]
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)  # [3,B,N]

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return Qwen3VLMoeModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )


def load_balancing_loss_func(
    gate_logits: Union[torch.Tensor, tuple[torch.Tensor], None],
    num_experts: Optional[int] = None,
    top_k=2,
    attention_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, int]:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        gate_logits:
            Logits from the `gate`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`torch.Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    if isinstance(gate_logits, tuple):
        compute_device = gate_logits[0].device
        concatenated_gate_logits = torch.cat([layer_gate.to(compute_device) for layer_gate in gate_logits], dim=0)
        # concatenated_gate_logits: [num_layers*B*N,num_experts]

    routing_probabilities = torch.nn.functional.softmax(
        concatenated_gate_logits, dim=-1
    )  # [num_layers*B*N,num_experts]

    _, selected_experts = torch.topk(routing_probabilities, top_k, dim=-1)  # [num_layers*B*N,top_k]

    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)  # [num_layers*B*N,top_k,num_experts]

    if attention_mask is None:
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)  # [top_k,num_experts]

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.mean(routing_probabilities, dim=0)  # [num_experts]
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)

        # Compute the mask that masks all padding tokens as 0 with the same shape of expert_mask
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )  # [num_layers*B*N,top_k,num_experts]

        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )  # [top_k,num_experts]

        # Compute the mask that masks all padding tokens as 0 with the same shape of tokens_per_expert
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )  # [num_layers*B*N,num_experts]

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.sum(routing_probabilities * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )  # [num_experts]

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


class Qwen3VLMoeForConditionalGeneration(Qwen3VLMoePreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {}
    _tied_weights_keys = ["lm_head.weight"]
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    config: Qwen3VLMoeConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLMoeModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        self.model.set_decoder(decoder)

    def get_decoder(self):
        return self.model.get_decoder()

    def get_video_features(
        self, pixel_values_videos: torch.FloatTensor, video_grid_thw: Optional[torch.LongTensor] = None
    ):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw)

    def get_image_features(self, pixel_values: torch.FloatTensor, image_grid_thw: Optional[torch.LongTensor] = None):
        return self.model.get_image_features(pixel_values, image_grid_thw)

    # Make modules available through conditional class for BC
    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen3VLMoeCausalLMOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.

        Example:
        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration

        >>> model = Qwen3VLMoeForConditionalGeneration.from_pretrained("Qwen/Qwen3-VL-30B-A3B-Instruct", dtype="auto", device_map="auto")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-30B-A3B-Instruct")

        >>> messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
                    },
                    {"type": "text", "text": "Describe this image in short."},
                ],
            }
        ]

        >>> # Preparation for inference
        >>> inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        >>> inputs = inputs.to(model.device)

        >>> # Generate
        >>> generated_ids = model.generate(**inputs, max_new_tokens=128)
        >>> generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        >>> processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "A woman in a plaid shirt sits on a sandy beach at sunset, smiling as she gives a high-five to a yellow Labrador Retriever wearing a harness. The ocean waves roll in the background."
        ```"""

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]  # [B,N,hidden_size]

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])  # [B,N_kept,vocab_size]

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

        aux_loss = None
        if kwargs.get("output_router_logits", False):
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.config.text_config.num_experts,
                self.config.text_config.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.config.text_config.router_aux_loss_coef * aux_loss.to(
                    loss.device
                )  # make sure to reside in the same device

        return Qwen3VLMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            rope_deltas=outputs.rope_deltas,
            last_hidden_state=hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_cache=use_cache,
            **kwargs,
        )

        # Qwen3VLMoe position_ids are prepareed with rope_deltas in forward
        model_inputs["position_ids"] = None

        if cache_position[0] != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        return model_inputs

    def _get_image_nums_and_video_nums(
        self,
        input_ids: Optional[torch.LongTensor],
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        These parameters are not passed through the processor to avoid unpredictable impacts from interface modifications.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary.

        Returns:
            image_nums (`torch.LongTensor` of shape `(batch_size, num_images_sample)`)
            video_nums (`torch.LongTensor` of shape `(batch_size, num_videos_sample)`)
        """
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        if inputs_embeds is not None:
            vision_start_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(vision_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            image_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            video_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            vision_start_mask = input_ids == vision_start_token_id
            image_mask = input_ids == image_token_id
            video_mask = input_ids == video_token_id

        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)

        return image_nums, video_nums

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: Optional[torch.LongTensor] = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        # Overwritten -- Support for expanding tensors without a batch size dimension
        # e.g., pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, second_per_grid_t
        # pixel_values.shape[0] is sum(seqlen_images for samples)
        # image_grid_thw.shape[0] is sum(num_images for samples)

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    # split images into samples
                    samples = torch.split(image_grid_thw, list(image_nums))
                    # compute the sequence length of images for each sample
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    # get the num of images for each sample
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "second_per_grid_ts":
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=list(video_nums), repeat_times=expand_size
                    )
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if (
                    key != "cache_position"
                    and dict_to_expand[key] is not None
                    and isinstance(dict_to_expand[key], torch.Tensor)
                    and key not in visual_keys
                ):
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs


__all__ = [
    "Qwen3VLMoeVisionModel",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3VLMoeModel",
    "Qwen3VLMoePreTrainedModel",
    "Qwen3VLMoeTextModel",
]
