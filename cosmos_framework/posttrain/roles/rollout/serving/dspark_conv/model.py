# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``Qwen3DSparkConvModel`` for vLLM 0.30.0: a DSpark draft on DFlash2's convolution layers.

Ported from `cosmos_specdec_train/vllm_plugin/cosmos_specdec_vllm/dspark_conv.py` (written for vLLM 0.34), of
which this keeps the model and the chain over the vocabulary. The layers are DFlash2's, a grouped dynamic
convolution around the attention and the MLP of every layer; the heads are DSpark's Markov and confidence heads,
the Markov head with a hidden MLP (``dflash_config.markov_hidden_mlp``). Of the draft's config it reads, beside
what vLLM's own DSpark and DFlash2 classes read: ``markov_skip_first_slot``, ``dflash_config.markov_hidden_mlp``
and ``sample_from_anchor``, which also sizes the block of the convolutions. ``DRAFT_TOP_K_ENVIRONMENT`` and
``DRAFT_TOP_P_ENVIRONMENT`` truncate a sampled draft (``chain.shape_draft_logits``).

What vLLM 0.30.0 lacks and this supplies:

* ``Qwen3DSparkForCausalLM`` builds ``Qwen3DSparkModel`` by its module name (0.34: a class attribute), so the
  backbone class stands under that name while the draft is built;
* a draft model cannot declare its speculator (0.34: ``speculator_config_class``), so building this draft has
  ``DSparkSpeculator`` draw its blocks with `chain.sample_chain`; any other DSpark draft keeps vLLM's chain;
* vLLM computes draft logits with the target's LM head through its ``LogitsProcessor``, which needs a head of
  vLLM's linear layers. A target that keeps a plain replicated head is applied directly; a head split over the
  ranks goes through the processor.

Tensor parallelism. Every rank drafts from its own copy of the target's hidden states, and the copies agree to
their last digits only, so building this draft also has every rank take the sampler's output and the drafted
block from rank 0 (``serving.tp_ranks``, the release's `ranks.py` for vLLM 0.30.0). Without it a rank that
drafts another block serves the request from another sequence than the others from that step on.

Not ported: the trellis sampler, the MXFP8 kernels and the throughput-sized verification budget of the drafter
package's serving release; they change speed, not which tokens are drawn.

Weights. The draft is frozen. It shares the target's embedding and LM head unless its export carries its own
(vLLM keeps a draft's own copy when it differs from the target's). A load, the first one and every reload after a
level-2 wake, writes only modules the draft owns (``owned_weights``): a tensor of a module shared with the target
is skipped, because the weight sync owns it. After its first reload a worker restores the draft from host memory
(``vllm_weights._vllm_reload_draft_weights``), which holds the tensors ``owned_weights`` passed.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import weakref
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models import qwen3_dspark
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM, Qwen3DSparkModel
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from cosmos_framework.posttrain.roles.rollout.serving import tp_ranks
from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import (
    ARCHITECTURE,
    DRAFT_TOP_K_ENVIRONMENT,
    DRAFT_TOP_P_ENVIRONMENT,
    VLLM_VERSION,
)
from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv.chain import MarkovHiddenMLP, sample_chain
from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv.preflight import check_draft_pair

# vLLM configures handlers for its own "vllm" logger namespace only; a child name keeps these lines in the engine log.
logger = init_logger("vllm.posttrain.dspark_conv")

# The keys of ``dflash_config`` that ask for a head this class does not serve, and what each head is.
_NOT_SERVED = {
    "markov_hidden_gate": "a gated Markov head",
    "slot_embed": "a learned vector for each masked position",
}
_CHAIN_INSTALLED = "_posttrain_dspark_conv_chain"
# Name parts of the tensors of the two modules a draft can share with its target.
_SHARED_PARTS = ("embed_tokens", "lm_head")


def install_chain() -> None:
    """Have this process's DSpark speculators draw a `Qwen3DSparkConvForCausalLM` draft with `sample_chain`.

    Patches the method on vLLM 0.30.0's ``DSparkSpeculator``, so a subclass of it (the suffix-first speculator)
    draws this draft the same way, whichever was installed first. Other DSpark drafts keep vLLM's chain.
    """
    if getattr(DSparkSpeculator, _CHAIN_INSTALLED, False):
        return
    stock = DSparkSpeculator._sample_sequential

    def _sample_sequential(self: DSparkSpeculator, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if isinstance(self.model, Qwen3DSparkConvForCausalLM):
            sample_chain(self, num_reqs, head_hidden)
        else:
            stock(self, num_reqs, head_hidden)

    DSparkSpeculator._sample_sequential = _sample_sequential
    setattr(DSparkSpeculator, _CHAIN_INSTALLED, True)


@contextlib.contextmanager
def _building(backbone: type[Qwen3DSparkModel]) -> Iterator[None]:
    """Within the block, vLLM 0.30.0's ``Qwen3DSparkForCausalLM.__init__`` builds ``backbone``: it names its
    backbone class by the module global ``Qwen3DSparkModel``."""
    stock = qwen3_dspark.Qwen3DSparkModel
    qwen3_dspark.Qwen3DSparkModel = backbone
    try:
        yield
    finally:
        qwen3_dspark.Qwen3DSparkModel = stock


class DSparkConvDecoderLayer(DFlash2Qwen3DecoderLayer):
    """DFlash2's decoder layer, with the block of its convolutions sized for a DSpark draft."""

    def __init__(self, vllm_config: VllmConfig, *, config: Any, **kwargs: Any) -> None:
        super().__init__(vllm_config, config=config, **kwargs)
        # DFlash2 sizes the block of a convolution as the bonus token plus the masks. A draft that samples from
        # the anchor has no separate query for a bonus token, so its block is the draft length alone.
        if getattr(config, "sample_from_anchor", True):
            num_queries = vllm_config.speculative_config.num_speculative_tokens
            self.attention_conv.block_size = self.mlp_conv.block_size = num_queries


class Qwen3DSparkConvModel(Qwen3DSparkModel):
    """vLLM's DSpark backbone on convolution layers, with the hidden MLP of the Markov head."""

    decoder_layer_cls = DSparkConvDecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = "") -> None:
        speculative = vllm_config.speculative_config
        config = speculative.draft_model_config.hf_config
        dflash_config = getattr(config, "dflash_config", None) or {}
        # Refused before a layer is built: the weights of such a head would have nowhere to load.
        for key, head in _NOT_SERVED.items():
            if dflash_config.get(key):
                raise ValueError(
                    f"the draft's dflash_config.{key} asks for {head}, which {ARCHITECTURE} does not serve"
                )
        if getattr(config, "dspark_draft_topk", None) is not None:
            raise ValueError(f"dspark_draft_topk is not supported by {ARCHITECTURE}")
        block_size = dflash_config.get("block_size", getattr(config, "block_size", None))
        if block_size is not None and speculative.num_speculative_tokens > block_size:
            raise ValueError(
                f"num_speculative_tokens={speculative.num_speculative_tokens} exceeds the block of {block_size} "
                "positions this draft was trained to predict"
            )
        super().__init__(vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix)
        width = dflash_config.get("markov_hidden_mlp")
        self.markov_hidden_mlp: MarkovHiddenMLP | None = (
            MarkovHiddenMLP(config.hidden_size, config.markov_rank, width) if width else None
        )
        # Whether the first drafted token takes no Markov bias. It has to match how the head was trained: a head
        # trained with the bias at that position has folded it into its base logits and still needs it. Hence
        # the default, which keeps the bias.
        self.markov_skip_first_slot = bool(getattr(config, "markov_skip_first_slot", False))
        # The truncation of a sampled draft (`chain.shape_draft_logits`); 0 and 1.0 leave the draft as it is.
        self.draft_top_k = int(os.environ.get(DRAFT_TOP_K_ENVIRONMENT) or 0)
        self.draft_top_p = float(os.environ.get(DRAFT_TOP_P_ENVIRONMENT) or 1.0)
        if self.draft_top_k < 0 or not 0.0 < self.draft_top_p <= 1.0:
            raise ValueError(
                f"{DRAFT_TOP_K_ENVIRONMENT} must be >= 0 and {DRAFT_TOP_P_ENVIRONMENT} in (0, 1], got "
                f"{self.draft_top_k} and {self.draft_top_p}"
            )


class Qwen3DSparkConvForCausalLM(Qwen3DSparkForCausalLM):
    """The draft vLLM's model registry builds for ``Qwen3DSparkConvModel`` (`hook.install`)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        version = importlib.metadata.version("vllm")
        if version != VLLM_VERSION:
            raise RuntimeError(
                f"posttrain's {ARCHITECTURE} draft is written for vllm=={VLLM_VERSION}, found {version}; a later "
                "vLLM serves this draft with the drafter package's own plugin (cosmos_specdec_vllm)"
            )
        target = str(vllm_config.model_config.model)
        draft = str(vllm_config.speculative_config.draft_model_config.model)
        if Path(target).is_dir() and Path(draft).is_dir():
            check_draft_pair(target, draft)
        with _building(Qwen3DSparkConvModel):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The embedding and the LM head this draft built. vLLM replaces either with the target's module when the
        # draft's export carries none of its own (or an identical one) and frees the draft's; a weak reference
        # tells which one is live without keeping the freed module's memory.
        self._built_embedding = weakref.ref(self.model.embed_tokens)
        self._built_head = weakref.ref(self.lm_head)
        install_chain()
        tp_ranks.install(default="on")

    def shared_with_target(self) -> tuple[str, ...]:
        """Which of ``embed_tokens`` and ``lm_head`` are the target's modules now."""
        shared = []
        if self.model.embed_tokens is not self._built_embedding():
            shared.append("embed_tokens")
        if self.lm_head is not self._built_head():
            shared.append("lm_head")
        return tuple(shared)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``[N, H]`` draft hidden states -> ``[N, V]`` logits before the Markov bias."""
        head = self.lm_head
        if isinstance(head, nn.Linear):
            # The target's own head, whole on every rank: applied as the target applies it.
            logits = F.linear(hidden_states, head.weight)
            scale = self.logits_processor.scale
            return logits if scale == 1.0 else logits * scale
        return super().compute_draft_logits(hidden_states)

    def owned_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        """The tensors of ``weights`` that belong to modules the draft owns.

        vLLM replaces the embedding and the LM head of a draft without its own by the target's when the engine is
        built: a tensor of such a module is left out, so a draft checkpoint never overwrites a weight the target
        trains. A reload after a level-2 wake keeps only these in host memory
        (``vllm_weights._vllm_reload_draft_weights``).
        """
        shared = self.shared_with_target()
        skipped: list[str] = []
        for name, tensor in weights:
            if any(part in name for part in shared):
                skipped.append(name)
                continue
            yield name, tensor
        if skipped:
            logger.info(
                "%s draft: %d tensors belong to modules shared with the target and were not loaded: %s",
                ARCHITECTURE,
                len(skipped),
                skipped,
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Load the draft's export into the modules the draft owns.

        A reload after a level-2 wake goes through here as well, from the checkpoint or from the worker's host
        copy: either way a tensor of a module shared with the target is skipped here (``owned_weights``).
        """
        super().load_weights(self.owned_weights(weights))
