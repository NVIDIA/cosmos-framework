# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Request-local text K/V reuse policy of the shared sampling executor (RF-033-2 B).

The original model caches the understanding (text) K/V of the first denoising forward of a request and runs the
later steps gen-only against it (``projects/cosmos3/cosmos3/models/omni_mot_model.py`` at T ``f29a23915ed``). This
module transcribes its policy for ``MoTPipelineExecutor.generate_latents``:

* ``can_reuse_pack_templates`` = ``_can_reuse_inference_pack_templates`` (:3360-3372) and ``can_reuse_text_kv`` =
  ``_can_reuse_inference_text_kv`` (:3374-3406), the rank-local predicates;
* ``request_reuse`` = the setup sequence (:4218, :4290-4333): templates predicate, text-KV predicate, one uint8 MIN
  agreement over the sampling alignment group (``sampling_batches.SamplingAlignment``: every rank that shares the
  forwards' collectives, where the original at T agreed over the FSDP shard group and then the CFG-parallel pair), then one cache stack per guidance branch (conditional always; the shared batched stack under batched
  CFG, else the unconditional stack when ``guidance != 1.0``);
* ``TextKVReuse.memory_for`` = the per-call selection of ``_single_velocity_fn`` (:4346-4361): keyed by the identity
  of the token list, the unconditional stack created lazily (:4356-4357, a shard peer may force the unconditional
  branch on a rank whose own step is unguided), a fresh memory state per call; ``batched_memory`` = :4428-4430;
* ``TextKVReuse.installed`` = the install before the solver run and the restore in ``finally`` (:4322, :4766-4768).

The memory mechanics (cache stacks, layout, cached-text attention, dispatch install / restore) stay in
``model/mot/inference_text_kv_memory.py`` and are reached through ``cosmos_framework.runtime.assembly.text_kv_memory_bindings``
on every request, so this trainer module imports no model module.

Two declared differences from the original, both recorded in ``task_records/RF-033-2.md`` (B):

* D-B1 (narrowing): a network without the decoder stack the installer rewires (``net.language_model.model.layers``)
  is ineligible before any collective and nothing is installed, with one warning per process. Reachable only by
  test doubles (the CPU regression tests drive a bare ``nn.Module`` denoiser); the original never meets a network
  without a decoder stack; the installer's foreign-dispatcher raise is kept for real networks.
* The shadow repacks every step (today's RF-030 behaviour); the original reuses its packed template. Numerically
  neutral because packing is step-deterministic and the memory re-derives its layout from the fresh pack; the
  template predicate still feeds ``reuse_pack_templates`` as in the original (template reuse itself is MR-C).

The route has no velocity postprocess hook and never skips the unconditional text tokens, so the original's
``has_velocity_postprocess`` and ``skip_text_tokens_for_cfg`` inputs are the constants ``False`` here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.runtime.assembly import TextKVMemoryBindings, text_kv_memory_bindings
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
    from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
    from cosmos_framework.data.sequence_packing import SequencePlan
    from cosmos_framework.parallelism.mesh import ParallelDims
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline
    from cosmos_framework.trainer.pipelines.mot.sampling_batches import SamplingAlignment

_UNBOUND_WARNED = False


def decoder_layers(net: torch.nn.Module | None) -> Sequence[torch.nn.Module] | None:
    """The decoder stack the installer rewires (the original's ``net.language_model.model.layers``), else ``None``."""
    language_model = getattr(net, "language_model", None)
    model = getattr(language_model, "model", None)
    return getattr(model, "layers", None)


def can_reuse_pack_templates(config: Any, plans: Sequence[SequencePlan], data: GenerationDataClean) -> bool:
    """Whether denoising can reuse request-local packed metadata templates (``_can_reuse_inference_pack_templates``)."""
    if data.num_vision_items_per_sample is not None:
        return False
    if config.video_temporal_causal:
        return False
    if config.sound_gen and any(plan.has_sound for plan in plans):
        return False
    return True


def layers_support_text_kv_reuse(layers: Sequence[Any] | None) -> bool:
    """False when any decoder layer opts out of request-local text K/V reuse (``supports_text_kv_reuse = False``)."""
    return layers is not None and all(getattr(layer, "supports_text_kv_reuse", True) for layer in layers)


def can_reuse_text_kv(
    config: Any,
    parallel_dims: ParallelDims | None,
    plans: Sequence[SequencePlan],
    data: GenerationDataClean,
    *,
    reuse_pack_templates: bool,
    has_velocity_postprocess: bool,
) -> bool:
    """Rank-local eligibility for request-local text K/V reuse (``_can_reuse_inference_text_kv``).

    The caller must MIN-reduce this result over every participating FSDP, CFG-parallel and EP group before
    installing the cache.
    """
    if has_velocity_postprocess or not reuse_pack_templates:
        return False
    # CFG parallelism and FSDP are safe when the caller synchronizes eligibility: caches stay rank-local. CP changes
    # the attention layout and remains excluded pending separate validation.
    if parallel_dims is not None and parallel_dims.cp_enabled:
        return False
    # CFG parallelism with a dense shard group (expert FSDP in inference implies one) is excluded: the CFG ranks run
    # different branches, so a guidance change sends one branch to a cold text cache while its shard peers reuse a
    # warm one, and only the cold ranks run the text-only modules (a separately sharded reasoner MLP, the
    # understanding experts) and their weight gathers. Without a shard group no collective spans the two branches.
    if parallel_dims is not None and parallel_dims.cfgp_enabled and parallel_dims.dp_shard_enabled:
        return False
    # The ordinary pathway only: "multiview" runs different attention per layer, which this cache has not been
    # validated against, and "three_way" a different pack shape.
    # Cached text attention bypasses the per-token pose transform.
    if getattr(getattr(config, "camera_pose", None), "method", "none") != "none":
        return False
    if config.joint_attn_implementation != "two_way":
        return False
    if config.video_temporal_causal:
        return False
    if config.sound_gen and any(plan.has_sound for plan in plans):
        return False
    if data.batch_size != 1 or len(plans) != 1:
        return False
    if data.num_vision_items_per_sample is not None:
        return False
    return True


@dataclasses.dataclass
class TextKVReuse:
    """One request's cache stacks and attention-dispatch scope; inert when the request is ineligible."""

    net: torch.nn.Module
    bindings: TextKVMemoryBindings | None
    layer_count: int
    cond_tokens: list[list[int]]
    uncond_tokens: list[list[int]]
    cond_cache: list[Any] | None = None
    uncond_cache: list[Any] | None = None
    batched_cache: list[Any] | None = None

    @property
    def eligible(self) -> bool:
        return self.bindings is not None

    def memory_for(self, tokens: list[list[int]]) -> dict[str, MemoryState]:
        """The ``memory=`` keyword of one sequential forward: the branch's stack by token-list identity, else nothing.

        Returned as keyword arguments so an ineligible request calls ``_velocity`` exactly as before.
        """
        if self.bindings is None:
            return {}
        if tokens is self.cond_tokens:
            cache = self.cond_cache
        elif tokens is self.uncond_tokens:
            if self.uncond_cache is None:
                self.uncond_cache = self.bindings.make_cache(self.layer_count)
            cache = self.uncond_cache
        else:
            return {}
        return {} if cache is None else {"memory": self.bindings.memory_state(cache)}

    def batched_memory(self) -> dict[str, MemoryState]:
        """The ``memory=`` keyword of the fused conditional+unconditional forward: the shared stack, else nothing."""
        if self.bindings is None or self.batched_cache is None:
            return {}
        return {"memory": self.bindings.memory_state(self.batched_cache)}

    @contextmanager
    def installed(self) -> Iterator[None]:
        """Install the memory-aware attention dispatch on the decoder layers for the solver run; restore in ``finally``."""
        if self.bindings is None:
            yield
            return
        previous = self.bindings.install_dispatch(self.net)
        try:
            yield
        finally:
            self.bindings.restore_dispatch(previous)


def request_reuse(
    pipeline: MoTPipeline,
    plans: Sequence[SequencePlan],
    data: GenerationDataClean,
    *,
    cond_tokens: list[list[int]],
    uncond_tokens: list[list[int]],
    guidance: float,
    batched_cfg: bool,
    alignment: SamplingAlignment,
) -> TextKVReuse:
    """Decide one request's text K/V reuse as the original did and allocate its cache stacks.

    Order on every rank: the decoder-stack guard (D-B1, no collective when it fails), the templates and text-KV
    predicates, their agreement over ``alignment`` (one uint8 MIN whenever it has a group: the CFG-parallel pair must
    agree before either installs the request-local dispatch, and a cached rank skips the understanding tower's MoE
    layers, so their EP dispatch and combine too), then the stacks: conditional always; the shared batched stack under ``batched_cfg``; else the
    unconditional stack when ``guidance != 1.0`` (a later unconditional forward creates it lazily otherwise).
    """
    global _UNBOUND_WARNED
    net = pipeline.net
    layers = decoder_layers(net)
    if layers is None:
        if not _UNBOUND_WARNED:
            _UNBOUND_WARNED = True
            log.warning(
                "Request-local text K/V reuse is off: the network has no language_model.model.layers decoder stack "
                f"({type(net).__name__}); the original route never samples with such a network."
            )
        return TextKVReuse(net, None, 0, cond_tokens, uncond_tokens)
    if not layers_support_text_kv_reuse(layers):
        return TextKVReuse(net, None, len(layers), cond_tokens, uncond_tokens)
    reuse_pack_templates = can_reuse_pack_templates(pipeline.config, plans, data)
    eligible = can_reuse_text_kv(
        pipeline.config,
        pipeline.parallel_dims,
        plans,
        data,
        reuse_pack_templates=reuse_pack_templates,
        has_velocity_postprocess=False,
    )
    (eligible,) = alignment.all_allow(eligible)
    if not eligible:
        return TextKVReuse(net, None, len(layers), cond_tokens, uncond_tokens)
    bindings = text_kv_memory_bindings()
    reuse = TextKVReuse(net, bindings, len(layers), cond_tokens, uncond_tokens)
    # Cond cache covers no-CFG steps. When the fused path is eligible, CFG steps use the batched stack only; skip
    # allocating the unused uncond stack. Otherwise keep the sequential cond+uncond pair.
    reuse.cond_cache = bindings.make_cache(reuse.layer_count)
    if batched_cfg:
        reuse.batched_cache = bindings.make_cache(reuse.layer_count)
    elif guidance != 1.0:
        reuse.uncond_cache = bindings.make_cache(reuse.layer_count)
    return reuse
