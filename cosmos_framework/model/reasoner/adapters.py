# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import importlib
from collections.abc import Callable

import torch
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock

from cosmos_framework.model.attention.attention_chunks import plan_varlen_attention_chunks
from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import make_single_vision_forward


def _make_qwen3_vl_forward(model: torch.nn.Module) -> Callable:
    # Resolve the output dataclass from the actual runtime module. Both dense and
    # MoE name it "<ModelClass>OutputWithPast" (Qwen3VLModel -> Qwen3VLModelOutputWithPast,
    # Qwen3VLMoeModel -> Qwen3VLMoeModelOutputWithPast) and both expose the only fields
    # this patch populates: (last_hidden_state, past_key_values, rope_deltas).
    model_module = importlib.import_module(type(model).__module__)
    output_cls = getattr(model_module, f"{type(model).__name__}OutputWithPast")

    # The forward body lives in the model layer so the framework-native backbones can install it
    # without importing this module's attention and Transformers-MoE dependencies.
    return make_single_vision_forward(output_cls)


def _make_qwen3_vl_vision_batched_forward() -> Callable:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        apply_rotary_pos_emb_vision,
        eager_attention_forward,
    )

    def batched_forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs,
    ):
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        chunk = int(lengths[0])
        uniform = bool(torch.all(lengths == lengths[0]))

        if uniform and chunk > 0:
            # [1, heads, chunks * chunk, dim] -> [chunks, heads, chunk, dim]. The chunk
            # axis becomes the batch axis, which is what the loop was expressing.
            chunks = query_states.shape[2] // chunk

            def _fold(t):
                return t.squeeze(0).reshape(self.num_heads, chunks, chunk, -1).permute(1, 0, 2, 3).contiguous()

            attn_output, _ = attention_interface(
                self,
                _fold(query_states),
                _fold(key_states),
                _fold(value_states),
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                is_causal=False,
                **kwargs,
            )
            # attention_interface returns [chunks, chunk, heads, dim]; restore token order.
            attn_output = attn_output.reshape(chunks * chunk, self.num_heads, -1)
        else:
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
            attn_output = torch.cat(attn_outputs, dim=1).squeeze(0)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)

    return batched_forward


def _make_qwen3_vl_moe_block_forward() -> tuple[type[torch.nn.Module], Callable, Callable]:
    # Local imports: native_kernels imports triton at module scope, and the dense (non-MoE)
    # backbones must not pay that import.
    from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import Qwen3VLMoeTextExpertsGroupedMm  # noqa: I001 - source import order (RF-027 N12 extraction)
    from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
        _weighted_expert_counts,
        _weighted_mean,
    )
    from cosmos_framework.model.common.load_balancing_stats import LBLMetadata

    def route(
        self: Qwen3VLMoeTextSparseMoeBlock,
        hidden_states: torch.Tensor,  # [num_tokens,hidden_size]
        token_mask: torch.Tensor | None,  # [num_tokens]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, LBLMetadata]:  # [N,K], [N,K], [E], statistics
        """Everything the block does before its experts, as one function of tensors ``torch.compile`` captures
        whole: under expert parallelism the block cannot compile whole (see ``ExpertParallelRegionCompiler``),
        so this region compiles on its own. It takes the block as an argument rather than being a bound
        method, so a compiled copy held by a deep-copied block still routes with that block's own weights.
        """
        token_weight = None if token_mask is None else token_mask.to(torch.float32)  # [num_tokens] or None

        router_logits = self.gate(hidden_states)  # [num_tokens,num_experts]
        routing_weights = torch.nn.functional.softmax(
            router_logits, dim=-1, dtype=torch.float
        )  # [num_tokens,num_experts]
        topk_scores, expert_indices = torch.topk(
            routing_weights, self.top_k, dim=-1
        )  # [num_tokens,top_k], [num_tokens,top_k]
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)  # [num_tokens,top_k]
        # The experts weight an fp32 SwiGLU with these, so they stay fp32 rather than rounding to the activation dtype.
        if token_weight is not None:
            # A zero combine weight is the implementation-independent half of making a padding
            # row inert, as it is in the cosmos3 gen-tower block: the row contributes nothing to
            # the output and no gradient to the experts it was nominally dispatched to, whether
            # or not the experts skip its compute.
            topk_scores = topk_scores * token_weight.unsqueeze(1).to(topk_scores.dtype)  # [num_tokens,top_k]

        # The dispatch histogram, shared with the cosmos3 gen-tower block so both MoE paths
        # count the same thing: exactly the rows that reach the GEMM. Unmasked it is a histc
        # rather than a bincount, which would size its output from a device-side max and sync
        # the GPU on every MoE layer; masked it is a scatter-add of the 0/1 weights, which drops
        # the padding without an index-select — that would make the count's shape depend on how
        # many rows are real, the data-dependent shape this padded path exists to avoid.
        num_tokens_per_expert = _weighted_expert_counts(
            expert_indices, self.num_experts, token_weight
        )  # int32 [num_experts]

        # Per-layer load-balancing statistics, popped once per step by
        # moe_utils.collect_hf_moe_lbl_metadata and turned into the auxiliary loss. Only
        # mean_router_prob_per_expert carries gradient (the counts are a histogram), so the
        # aux loss trains the router alone — the standard Switch/GShard formulation.
        #
        # Compute the metadata in both the real forward and non-reentrant activation-checkpoint
        # recomputation so both passes save the same tensors. Return it explicitly for the
        # VLM decoder adapter, which publishes only the real forward's outputs outside the
        # checkpoint. Publishing from inside checkpointing would re-stash metadata after
        # the collector has already popped it, so the re-stash would never be cleared.
        # The module's reference to mean_router_prob_per_expert — a
        # tensor of the RECOMPUTED graph — would then pin that layer's recomputed activations
        # for the rest of the backward. With every layer doing it the recomputations accumulate
        # instead of being freed one at a time, which is what OOMs the 94-layer
        # Qwen3-VL-235B-A22B in its first backward.
        #
        # Every term is over real tokens only, so the loss a step reports does not move when
        # the collate happens to pad the batch further: the counts already skip the padding,
        # num_tokens is the number of rows behind them, and the mean router probability is
        # taken over the same rows.
        #
        # torch.full, not torch.tensor([...], device=...), for the scalars built here: the
        # latter builds the value in pageable host memory and copies it over, and a blocking
        # pageable H2D copy is cudaMemcpyAsync followed by cudaStreamSynchronize. That
        # synchronize drains everything this layer just queued — milliseconds of CPU stall
        # for 8 bytes, once per layer per step. full() fills on device, passing the scalar
        # as a kernel argument, so no host memory is involved and nothing waits. The masked
        # token count is a device-side sum of the mask for the same reason.
        lbl_metadata = LBLMetadata(
            num_tokens_per_expert=num_tokens_per_expert.to(dtype=torch.int64),  # [num_experts]
            num_tokens=(
                torch.full((1,), hidden_states.shape[0], dtype=torch.int64, device=hidden_states.device)
                if token_weight is None
                else token_weight.sum().to(torch.int64).reshape(1)
            ),  # [1]
            mean_router_prob_per_expert=_weighted_mean(routing_weights, token_weight).squeeze(0),  # [num_experts]
            top_k=torch.full((1,), self.top_k, dtype=torch.int64, device=hidden_states.device),  # [1]
        )

        return topk_scores, expert_indices, num_tokens_per_expert, lbl_metadata

    # Replaces Qwen3VLMoeTextSparseMoeBlock.forward from:
    #   transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe  (transformers v4.57.1)
    def forward_with_lbl_metadata(
        self: Qwen3VLMoeTextSparseMoeBlock,
        hidden_states: torch.Tensor,  # [B,T,D]
    ) -> tuple[torch.Tensor, LBLMetadata]:  # [B,T,D], per-layer statistics
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(-1, self.hidden_size)  # [num_tokens,hidden_size]

        # Which rows are real tokens, published for this step by moe_utils.set_hf_moe_token_mask.
        # Absent (None) means an unpadded stream, where every row counts. A stale mask from an
        # earlier step would silently mask the wrong rows, so its length is checked rather than
        # trusted: the collate pads each step to its own multiple of 16, so lengths differ.
        token_mask = getattr(self, "token_mask", None)  # [num_tokens] or None
        if token_mask is not None and token_mask.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                f"token_mask has {token_mask.shape[0]} rows but this forward has "
                f"{hidden_states.shape[0]}: moe_utils.set_hf_moe_token_mask must be called with "
                "this step's attention_mask before every forward."
            )
        topk_scores, expert_indices, num_tokens_per_expert, lbl_metadata = self._route_fn(
            self, hidden_states, token_mask
        )  # [num_tokens,top_k], [num_tokens,top_k], [num_experts], statistics
        routed_out = self.experts(
            hidden_states=hidden_states,
            topk_scores=topk_scores,
            expert_indices=expert_indices,
            num_tokens_per_expert=num_tokens_per_expert,
            token_mask=token_mask,
        )  # [num_tokens,hidden_size]
        # The routed output is reshaped like HF's 3-D input. HF puts the flat router logits
        # in the second slot, which its unmodified decoder layer discards and only
        # Qwen3VLMoePreTrainedModel._can_record_outputs reads (as `router_logits`,
        # OutputRecorder index=1) under `output_router_logits=True`, to feed HF's own
        # load_balancing_loss_func. This patch does not support that path — the aux loss is
        # built from reduced statistics rather than HF's router logits. Return metadata
        # for the checkpointed decoder, which never enables HF's router-logit recording.
        return routed_out.view(batch_size, -1, self.hidden_size), lbl_metadata  # [B,T,D], statistics

    return Qwen3VLMoeTextExpertsGroupedMm, route, forward_with_lbl_metadata


def _vision_attention_chunks(
    grid_thw: list[list[int]], max_padded_tokens: int
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Group complete frame sequences while bounding batch_size * max_sequence_length.

    Entries are (first_sequence, end_sequence, first_token, end_token, max_length).
    No frame is split or reordered. A single frame longer than the budget stays intact.
    """
    if max_padded_tokens <= 0 or not grid_thw or any(min(grid) <= 0 for grid in grid_thw):
        raise ValueError("Vision grids and the padded-token budget must be positive")
    lengths = [height * width for time, height, width in grid_thw for _ in range(time)]
    return plan_varlen_attention_chunks(lengths, max_padded_tokens)


def _make_qwen3_vl_vision_forwards(hf_attention_cosmos: Callable, max_padded_tokens: int) -> tuple[Callable, Callable]:
    def make_patched_vision_attention_forward(apply_rotary_pos_emb_vision: Callable) -> Callable:
        """Bind the patched forward to the rope helper of the attention's own modeling module.

        Dense and MoE ship separate copies of ``apply_rotary_pos_emb_vision``; resolving it per
        class (rather than importing one of them here) keeps each patched block calling the
        function its own module defines, as HF's unpatched code does.
        """

        # Replaces Qwen3VLVisionAttention/Qwen3VLMoeVisionAttention.forward from:
        #   transformers.models.qwen3_vl.modeling_qwen3_vl          (transformers v4.57.1)
        #   transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe  (transformers v4.57.1)
        def patched_vision_attention_forward(
            self,
            hidden_states: torch.Tensor,  # [N_patches,hidden_size]
            cu_seqlens: torch.Tensor,  # [num_sequences+1]
            rotary_pos_emb: torch.Tensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            max_seqlen: int | None = None,
            vision_attention_chunks: tuple[tuple[int, int, int, int, int], ...] | None = None,
            **kwargs,
        ) -> torch.Tensor:
            if max_padded_tokens == 0 and vision_attention_chunks is not None:
                raise ValueError("Single-call vision does not accept attention chunk plans")
            if max_seqlen is None:
                raise ValueError(
                    "varlen vision attention needs max_seqlen, which the patched vision tower "
                    "forward injects. Reaching here without it means the attention module was "
                    "patched but its tower was not, or a caller invoked the block directly."
                )
            if position_embeddings is None:
                raise ValueError(
                    "varlen vision attention needs position_embeddings; the vision tower builds the "
                    "(cos, sin) pair once and passes it to every block. HF keeps the parameter "
                    "optional for the superseded rotary_pos_emb calling convention, which this "
                    "forward does not implement (neither does the unpatched one — it unpacks the "
                    "pair unconditionally)."
                )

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

            # The adapter itself, not ALL_ATTENTION_FUNCTIONS[...]. Name-based dispatch would be
            # a hazard rather than a convenience here: this forward always passes cu_seqlens, and
            # the other implementations in that registry swallow unrecognized kwargs, so a tower
            # whose _attn_implementation changed after patching would drop them on the floor and
            # attend ACROSS image boundaries — wrong features, no error.
            if vision_attention_chunks is None:
                attn_output, _ = hf_attention_cosmos(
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
                )  # [1,N,num_heads,head_dim]
            else:
                outputs: list[torch.Tensor] = []
                for first, end, token_start, token_end, chunk_max in vision_attention_chunks:
                    # All heads for each complete frame stay together. FSDP still sees
                    # one vision/module forward; only independent attention calls split.
                    chunk_cu = cu_seqlens[first : end + 1] - token_start
                    output, _ = hf_attention_cosmos(
                        self,
                        query_states[:, :, token_start:token_end],
                        key_states[:, :, token_start:token_end],
                        value_states[:, :, token_start:token_end],
                        attention_mask=None,
                        scaling=self.scaling,
                        dropout=0.0 if not self.training else self.attention_dropout,
                        cu_seq_lens_q=chunk_cu,
                        cu_seq_lens_k=chunk_cu,
                        max_length_q=chunk_max,
                        max_length_k=chunk_max,
                        is_causal=False,
                    )
                    outputs.append(output)
                attn_output = torch.cat(outputs, dim=1)  # [1,N,num_heads,head_dim]

            attn_output = attn_output.reshape(seq_length, -1).contiguous()  # [N,hidden_size]
            attn_output = self.proj(attn_output)  # [N,hidden_size]
            return attn_output

        return patched_vision_attention_forward

    def make_patched_vision_tower_forward(tower_forward: Callable) -> Callable:
        """Wrap (rather than replace) the tower's bound forward: the body is HF's, unchanged.

        ``tower_forward`` comes in already bound, so the wrapper takes no ``self`` and is
        assigned as a plain instance attribute — binding it again would pass ``self`` twice.
        """

        def patched_vision_tower_forward(
            hidden_states: torch.Tensor,  # [N_patch,patch_dim]
            grid_thw: torch.Tensor,  # [N_media,3]
            **kwargs,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            # Packed sequence lengths are h*w per grid row (a t-frame video contributes t
            # sequences of the same length), so the longest sequence is max(h*w) — the same
            # value HF's FA2 branch derives from cu_seqlens, read here once for the whole
            # tower. int() is the device-to-host sync; it sits outside the compiled blocks.
            if max_padded_tokens:
                # Plan once outside the blocks and reuse during activation recomputation.
                # This replaces the existing host read; it adds none inside attention.
                chunks = _vision_attention_chunks(grid_thw.tolist(), max_padded_tokens)
                kwargs.setdefault("max_seqlen", max(chunk[-1] for chunk in chunks))
                kwargs["vision_attention_chunks"] = chunks if len(chunks) > 1 else None
            else:
                kwargs.setdefault("max_seqlen", int((grid_thw[:, 1] * grid_thw[:, 2]).max()))
            return tower_forward(hidden_states, grid_thw, **kwargs)

        return patched_vision_tower_forward

    return make_patched_vision_attention_forward, make_patched_vision_tower_forward
