# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Minimal HFModel for the vfm/ unified VLM training path.

Responsibilities:
  - ``__init__``: meta-init the underlying HF model via the appropriate
    AutoClass (``AutoModelForImageTextToText`` / ``AutoModel`` /
    ``AutoModelForCausalLM`` — see ``HFModel`` for selection rules);
    no weights are loaded.
  - ``tie_embeddings``: re-establishes the input/output embedding tie after
    FSDP wrapping + meta-materialization.
  - ``load_weights``: dispatches to ``load_vlm_model`` (VLM) or
    ``load_language_model`` (LLM) from ``safetensors_loader.py`` based on
    ``vision_config``; returns the set of checkpoint keys that were loaded.
  - ``forward``: pass-through returning logits.

FSDP wrapping lives in ``vfm/models/parallelize_vlm.py::parallelize()``,
NOT here — as does activation checkpointing, which ``parallelize_vlm.apply_ac``
owns via ``ptd_checkpoint_wrapper`` rather than HF's
``gradient_checkpointing_enable`` (see that function for why).
"""

import dataclasses
import inspect
import os
from collections import OrderedDict
from collections.abc import Callable, Iterator
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

import cosmos_framework.model.reasoner.edge  # noqa: F401  registers cosmos3_edge with transformers Auto classes

from cosmos_framework.contracts.training import Qwen35CaptionLoss
from cosmos_framework.model.reasoner.audio.adapters import _TIED_OUTPUT_PATCH_MARKER

from cosmos_framework.model.reasoner.embedding_tie import tie_word_embeddings
from cosmos_framework.model.reasoner.fused_ce import (
    FusedWeightedCEModelSpec,
    FusedWeightedCEOutput,
    native_packed_forward_kwargs,
)
from cosmos_framework.model.reasoner.parallel_spec import (
    ContextParallelBatchPolicy,
    ContextParallelModelSpec,
)
from cosmos_framework.model.reasoner.qwen3_vl.context_parallel import qwen3_vl_context_parallel_spec
from cosmos_framework.model.reasoner.qwen35_caption.model import named_parameters_with_qwen35_decay
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.input_probe import maybe_dump_pre_forward

if TYPE_CHECKING:
    from cosmos_framework.configs.base.defaults.reasoner import SoundUnderstandingConfig


class _ValidationVideoFeatureCache:
    """Rank-local GPU LRU for deterministic, repeated validation videos."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.entries: OrderedDict[tuple, tuple] = OrderedDict()
        self.calls = 0
        self.hits = 0
        self.misses = 0
        self.sync_dummy_encodes = 0
        self.global_all_hit_calls = 0
        self.bypassed_calls = 0
        self.hit_attested = False

    @staticmethod
    def _distributed_flag(value: bool, device: torch.device, op: torch.distributed.ReduceOp) -> bool:
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return value
        flag = torch.tensor([int(value)], device=device, dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=op)
        return bool(flag.item())

    def get_or_encode(
        self,
        cache_keys: list[str] | tuple[str, ...] | None,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        encode_fn: Callable,
        spatial_merge_size: int,
    ):
        local_cacheable = (
            grid_thw is not None
            and grid_thw.ndim == 2
            and isinstance(cache_keys, (list, tuple))
            and len(cache_keys) == int(grid_thw.shape[0])
        )
        grids: list[tuple[int, ...]] = []
        raw_sizes: list[int] = []
        if local_cacheable:
            grids = [tuple(int(value) for value in row.detach().cpu().tolist()) for row in grid_thw]
            raw_sizes = [grid[0] * grid[1] * grid[2] for grid in grids]
            local_cacheable = sum(raw_sizes) == int(pixel_values.shape[0])

        globally_cacheable = self._distributed_flag(
            local_cacheable, pixel_values.device, torch.distributed.ReduceOp.MIN
        )
        if not globally_cacheable:
            self.bypassed_calls += 1
            return encode_fn(pixel_values, grid_thw)

        merged_sizes = [size // (spatial_merge_size**2) for size in raw_sizes]
        resolved_keys = [(str(key), grid) for key, grid in zip(cache_keys, grids)]
        pixel_chunks = torch.split(pixel_values, raw_sizes, dim=0)
        available: dict[tuple, tuple] = {}
        missing: OrderedDict[tuple, int] = OrderedDict()
        call_hits = 0
        for index, key in enumerate(resolved_keys):
            entry = self.entries.get(key)
            if entry is None:
                missing.setdefault(key, index)
            else:
                self.entries.move_to_end(key)
                available[key] = entry
                call_hits += 1

        any_rank_missing = self._distributed_flag(bool(missing), pixel_values.device, torch.distributed.ReduceOp.MAX)
        if any_rank_missing and missing:
            miss_indices = list(missing.values())
            miss_pixels = torch.cat([pixel_chunks[index] for index in miss_indices], dim=0)
            miss_grids = torch.stack([grid_thw[index] for index in miss_indices], dim=0)
            fresh_main, fresh_deepstack = encode_fn(miss_pixels, miss_grids)
            fresh_main_splits = torch.split(
                fresh_main,
                [merged_sizes[index] for index in miss_indices],
                dim=0,
            )
            deepstack_splits = [
                torch.split(layer, [merged_sizes[index] for index in miss_indices], dim=0) for layer in fresh_deepstack
            ]
            for fresh_index, key in enumerate(missing):
                entry = (
                    fresh_main_splits[fresh_index].detach().clone(),
                    tuple(parts[fresh_index].detach().clone() for parts in deepstack_splits),
                )
                available[key] = entry
                self.entries[key] = entry
                self.entries.move_to_end(key)
                while len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
        elif any_rank_missing:
            encode_fn(pixel_chunks[0], grid_thw[:1])
            self.sync_dummy_encodes += 1
        else:
            self.global_all_hit_calls += 1

        ordered = [available[key] for key in resolved_keys]
        main = torch.cat([entry[0] for entry in ordered], dim=0)
        deepstack = [
            torch.cat([entry[1][layer] for entry in ordered], dim=0)
            for layer in range(len(ordered[0][1]) if ordered else 0)
        ]
        self.calls += 1
        self.hits += call_hits
        self.misses += len(missing)
        if call_hits and not self.hit_attested:
            print(
                "COSMOS_FRAMEWORK_VALIDATION_FEATURE_CACHE_HIT_ATTESTATION "
                f"rank={os.environ.get('RANK', '0')} capacity={self.capacity} hits={call_hits}",
                flush=True,
            )
            self.hit_attested = True
        return main, deepstack

    def clear(self) -> dict[str, int]:
        stats = {
            "calls": self.calls,
            "hits": self.hits,
            "misses": self.misses,
            "entries": len(self.entries),
            "sync_dummy_encodes": self.sync_dummy_encodes,
            "global_all_hit_calls": self.global_all_hit_calls,
            "bypassed_calls": self.bypassed_calls,
        }
        self.entries.clear()
        self.calls = self.hits = self.misses = 0
        self.sync_dummy_encodes = self.global_all_hit_calls = self.bypassed_calls = 0
        return stats


class HFModel(nn.Module):
    """Minimal HF model wrapper for the vfm/ unified VLM training path.

    Loads any HF causal LM or VL model on the meta device (no GPU memory)
    via the appropriate AutoClass — see selection rules below. Weights are NOT
    loaded in ``__init__``. Call :meth:`load_weights` after FSDP wrapping +
    explicit meta-tensor materialization so each rank only fills its own shard.

    AutoClass selection (by vision_config presence + ``auto_map``):
    - VLM with standard transformers registration (e.g. Qwen3-VL)
      → ``AutoModelForImageTextToText``.  Returns the full conditional-generation
      class (e.g. ``Qwen3VLForConditionalGeneration``), which exposes ``.logits``
      on forward output.  ``AutoModelForCausalLM`` raises ``ValueError`` for VLM
      configs (``Qwen3VLConfig`` is not registered for that auto class), so it
      cannot be used here.
    - VLM with custom ``auto_map`` (e.g. NemotronVL): the registered entry maps
      the full causal-LM class through ``AutoModel`` rather than
      ``AutoModelForImageTextToText`` — use ``AutoModel`` for this case only.
    - LLM (no ``vision_config``) → ``AutoModelForCausalLM``.  Standard causal LM
      with ``.logits``.

    Do NOT use ``AutoModel`` for the standard VLM path — it returns the backbone
    only (e.g. ``Qwen3VLModel``), which does NOT have ``.logits``.

    FSDP / TP wrapping is applied externally by ``parallelize()`` in
    ``vfm/models/parallelize_vlm.py``.
    """

    # Validation video cache state; __init__ sets these, the defaults cover wrappers built
    # with __new__ (tests) so forward/train do not depend on __init__ having run.
    _cosmos_validation_video_cache_keys = None
    _cosmos_validation_video_cache_active = False
    _cosmos_validation_video_feature_cache = None

    def fused_weighted_ce_spec(self) -> FusedWeightedCEModelSpec:
        """Bind native fusion and projection semantics to the shared CE adapter.

        This declares supported native interfaces explicitly. The CE backend
        itself is independent of model type; new native integrations supply
        the same hidden/weight protocol without copying the loss wrapper.
        """
        model_type = self.hf_config.model_type
        if model_type not in {"qwen3_vl", "qwen3_vl_moe", "nemotron_siglip2"}:
            raise NotImplementedError("This native model has no validated fused weighted CE binding")
        model = self.model

        def forward_hidden(*args: Any, **kwargs: Any) -> torch.Tensor:
            native_kwargs = kwargs
            if model_type == "nemotron_siglip2":
                if kwargs.get("valid_input_len") is not None:
                    raise ValueError("Prepare aligned packed inputs and labels before fused weighted CE")
                native_kwargs = native_packed_forward_kwargs(kwargs, packing_key="packing_args")
            hidden = model.model(*args, **native_kwargs).last_hidden_state
            # Signemo's native vocabulary projection casts hidden states to
            # its current head dtype; Qwen retains its native hidden dtype.
            if model_type == "nemotron_siglip2":
                hidden = hidden.to(model.lm_head.weight.dtype)
            return hidden

        def head_weight() -> torch.Tensor:
            # Direct fused projection must preserve boundary-only tied embedding training.
            weight = model.lm_head.weight  # [V,H]
            if getattr(model.lm_head, _TIED_OUTPUT_PATCH_MARKER, False):
                weight = weight.detach()  # [V,H]
            return weight

        return FusedWeightedCEModelSpec(forward_hidden, head_weight)

    def context_parallel_spec(self) -> ContextParallelModelSpec:
        """Bind validated native modules; shared CP owns communication and slicing."""
        if self.hf_config.model_type not in {"qwen3_vl", "qwen3_vl_moe"}:
            raise NotImplementedError("This native model has no validated context-parallel integration")
        # Only the validated native dense/MoE model interface is patched.
        spec = qwen3_vl_context_parallel_spec(
            self.model,
            fused_ce_enabled=bool(getattr(self.model, "_cosmos_fused_weighted_ce", False)),
            # Fuse audio placeholders before the shared decoder CP slice.
            keep_full_inputs=self.sound_und,
        )
        return spec

    def adapt_block_outputs(self, block: nn.Module) -> nn.Module:
        """Restore native output interfaces after optional compilation and before FSDP.

        Runs in eager mode too; decoder preparation belongs to model initialization.
        """
        if self.hf_config.model_type == "qwen3_vl_moe":
            from cosmos_framework.model.reasoner.hf_moe_lbl import add_hf_moe_lbl_adapter

            return add_hf_moe_lbl_adapter(block)
        return block

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, nn.Parameter]]:
        return named_parameters_with_qwen35_decay(self, prefix, recurse, remove_duplicate)

    def __init__(
        self,
        model_name_or_path: str,
        configured_model_name_or_path: str | None,
        sound_und: bool,
        sound_und_config: "SoundUnderstandingConfig | None",
    ):
        super().__init__()
        self.context_parallel_batch_policy: ContextParallelBatchPolicy | None = None
        self.model_name_or_path = model_name_or_path
        self.configured_model_name_or_path = configured_model_name_or_path or model_name_or_path
        self.sound_und = sound_und
        self.sound_und_config = sound_und_config
        self.sound_und_token_id: int | None = None

    def _configure_validation_video_feature_cache(self) -> None:
        capacity = int(os.environ.get("COSMOS_FRAMEWORK_VALIDATION_VIDEO_FEATURE_CACHE_SIZE", "0"))
        if capacity < 0:
            raise ValueError("COSMOS_FRAMEWORK_VALIDATION_VIDEO_FEATURE_CACHE_SIZE must be non-negative")
        if capacity == 0:
            return
        if self.hf_config.model_type != "qwen3_vl":
            raise RuntimeError("Framework validation feature cache currently supports only qwen3_vl")
        target = getattr(self.model, "model", None)
        visual = getattr(target, "visual", None)
        original = getattr(visual, "forward", None)
        spatial_merge_size = getattr(visual, "spatial_merge_size", None)
        if target is None or not callable(original) or not spatial_merge_size:
            raise RuntimeError("Framework validation feature cache could not resolve Qwen3-VL vision encoder")
        cache = _ValidationVideoFeatureCache(capacity)

        def cached_visual_forward(visual_self, pixel_values, grid_thw=None):
            del visual_self
            # Video ID and grid cannot distinguish equal-sized frame subsets. Check the CP
            # binding on every rank, including dummy calls, before any cache collectives.
            if (
                not self._cosmos_validation_video_cache_active
                or getattr(target, "_cosmos_cp_local_vision_group", None) is not None
            ):
                return original(pixel_values, grid_thw)
            return cache.get_or_encode(
                self._cosmos_validation_video_cache_keys,
                pixel_values,
                grid_thw,
                original,
                int(spatial_merge_size),
            )

        # c312482 applies ``patch_qwen3_vl_forward``, whose active video path
        # invokes ``self.visual(...)`` directly and bypasses both
        # ``get_video_features`` and ``get_image_features``.  Hook the actual
        # visual boundary so repeated validation media can reuse deterministic
        # features.  FSDP's per-block collectives remain aligned by
        # ``get_or_encode``: if any rank misses, every rank enters the native
        # visual stack once; only a global all-hit batch skips it collectively.
        visual.forward = MethodType(cached_visual_forward, visual)
        self._cosmos_validation_video_feature_cache = cache
        print(
            "COSMOS_FRAMEWORK_VALIDATION_FEATURE_CACHE_ENABLED_ATTESTATION "
            f"rank={os.environ.get('RANK', '0')} capacity={capacity} boundary=visual_forward",
            flush=True,
        )

    def clear_validation_video_feature_cache(self) -> dict[str, int] | None:
        if self._cosmos_validation_video_feature_cache is None:
            return None
        return self._cosmos_validation_video_feature_cache.clear()

    def train(self, mode: bool = True) -> "HFModel":
        """Keep immutable audio modules in eval mode while training the Reasoner."""
        if mode and self._cosmos_validation_video_feature_cache is not None:
            if self._cosmos_validation_video_feature_cache.entries:
                self.clear_validation_video_feature_cache()
        super().train(mode)
        if self.sound_und:
            if self.sound_und_config.freeze_encoder:
                self.model.sound_und_model.encoder.eval()
            if self.sound_und_config.freeze_projector:
                self.model.sound_und_model.projector.eval()
        return self

    @property
    def net(self) -> nn.Module:
        """Alias for ``self.model``. Matches the ``.net`` attribute that
        ``OmniMoTModel`` exposes, so ``vfm/utils/optimizer.py`` can iterate
        ``model.net.named_parameters()`` uniformly across model families."""
        return self.model

    def tie_embeddings(self) -> None:
        """Tie output embedding weight to input embedding, matching post_to_empty_hook behavior.

        Must be called AFTER ``parallelize()`` and AFTER the explicit
        meta-tensor materialization step (FSDP2 does not auto-materialize —
        see ``vlm_model._init_vlm`` step e), and BEFORE ``load_weights()`` so
        the tied pointer survives weight loading.

        Two strategies, matching the HF API split:
        1. ``get_output_embeddings()`` path — standard for most HF models.
        2. ``_tied_weights_keys`` fallback — some VLMs (notably
           ``Qwen3VLForConditionalGeneration``) define ``lm_head`` and
           ``_tied_weights_keys = ["lm_head.weight"]`` but do NOT override
           ``get_output_embeddings``.  For those, walk the dotted key to the
           owning module and assign its ``.weight`` directly.  See spec §8.3.

        Reference: the legacy VLM HF-model tie_embeddings implementation.
        The tie, gated on ``hf_config.tie_word_embeddings``, is
        ``model/reasoner/embedding_tie.tie_word_embeddings``; this method logs its outcome.
        """
        outcome = tie_word_embeddings(self.model, self.hf_config)
        if outcome.output_embeddings_tied:
            log.info("HFModel: tied input/output embeddings via get_output_embeddings")
        for key, tied in outcome.fallback_keys:
            if tied:
                log.info(f"HFModel: tied {key} via _tied_weights_keys fallback")
            else:
                log.warning(
                    f"HFModel.tie_embeddings: could not resolve path {key!r} on "
                    f"{type(self.model).__name__}; skipping tie (weights will "
                    f"remain untied for this key)."
                )

    # Keys the forward signature does not name but the model still consumes out of its
    # ``**kwargs``, so the signature-derived allowlist below would wrongly drop them:
    # second_per_grid_ts drives Qwen-VL temporal encoding, output_router_logits switches on
    # MoE load-balancing bookkeeping. Both arrive as a tensor or a bool, so the guards
    # torch.compile installs on them are cheap shape/dtype guards rather than the per-sample
    # value guards that make the stray string keys ruinous (see forward()).
    _FORWARD_KWARGS_PASSTHROUGHS: frozenset[str] = frozenset(
        {
            "second_per_grid_ts",
            "output_router_logits",
            # Standard HF varlen-attention metadata. The monkey-patched Qwen text
            # forward consumes these from **kwargs and threads them to every decoder layer.
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            # CPU-planned groups of complete packed conversations for bounded workspaces.
            "decoder_attention_chunks",
            # Context-parallel vision frames the offline-pack loader kept pixels for (single_vision_forward).
            "cp_vision_frame_plan",
        }
    )

    # Both set once and read every step. Class-level defaults rather than __init__
    # assignments because the test suite builds instances through __new__:
    #   _forward_keys_cache: derived from the forward signature on first use.
    #   _logged_dropped_forward_keys: keeps the drop set auditable without a log line per step.
    _forward_keys_cache: frozenset[str] | None = None
    _logged_dropped_forward_keys: bool = False

    @property
    def _forward_keys(self) -> frozenset[str]:
        """Kwargs that may reach ``self.model.forward``: what it declares, plus the known
        :attr:`_FORWARD_KWARGS_PASSTHROUGHS`.

        Read off the BOUND method, so ``self`` is already excluded and an instance-level
        monkey patch is honoured. VAR_POSITIONAL/VAR_KEYWORD entries are skipped: a
        ``**kwargs`` parameter matches anything, so counting it would admit every key and
        turn the allowlist back into a pass-through.

        A forward-wrapping patch therefore has to advertise the inputs it adds, or they get
        dropped here. ``patch_reasoner_audio_forward`` does: it publishes a ``__signature__``
        listing audio_features and friends as keyword-only (``inspect.signature`` prefers
        ``__signature__`` over the ``__wrapped__`` chain that ``functools.wraps`` installs,
        so the audio inputs survive). A future patch that only uses ``@wraps`` and pops its
        arguments out of ``**kwargs`` would need adding to
        :attr:`_FORWARD_KWARGS_PASSTHROUGHS`.

        Derived lazily on the first forward, so ``__init__`` has finished patching by then,
        and memoized rather than re-derived per step.
        """
        if self._forward_keys_cache is None:
            params = inspect.signature(self.model.forward).parameters
            declared = {
                name
                for name, param in params.items()
                if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            }
            if getattr(self.model, "_cosmos_fused_weighted_ce", False):
                declared.add("labels_are_next_token_targets")
            self._forward_keys_cache = frozenset(declared | self._FORWARD_KWARGS_PASSTHROUGHS)
        return self._forward_keys_cache

    def forward(self, **kwargs) -> torch.Tensor | Qwen35CaptionLoss | FusedWeightedCEOutput:
        """Pass-through forward. Returns logits (B, T, V).

        Forwards only the keys in :attr:`_forward_keys` and drops the rest, logging the
        dropped set once per process. What the data batch carries beyond model inputs:
        collate telemetry for VLMTokensPerSec (content_tokens, supervised_tokens,
        seq_max_len, sum_len_sq, predicted_runtime_ms), decode leftovers and collate
        scaffolding (raw_image, raw_video, token_mask, pad_token_id, ignore_index, collated),
        keys belonging to other architectures (image_sizes is LLaVA-style; Qwen-VL uses
        image_grid_thw), and per-sample WebDataset bookkeeping (__url__, __key__,
        dataset_name, dialog_str, sample_index, ...).

        An allowlist, not a blocklist, because HF models funnel unrecognized kwargs down
        into EVERY decoder layer, where torch.compile turns them into guards. ``__url__`` is
        a fresh string each step, so its equality guard fails every step: Dynamo recompiles
        until it trips ``recompile_limit`` (8) and then abandons that code object for the
        rest of the run. Under activation checkpointing all blocks share the single
        ``CheckpointWrapper.forward`` code object, so one stray string key silently reverts
        the whole model to eager after eight steps, having paid eight compilations for it.
        A blocklist reopens that hole the moment the data pipeline grows a field.

        Forces use_cache=False for training, applied after filtering because not every HF
        forward names use_cache in its signature (Qwen3-VL takes it via ``**kwargs``).

        For Nemotron VL (``nemotron_vl`` or its remote-code name
        ``nemotron_siglip2``): attention_mask is also dropped.
        NemotronVLModel.get_rope_index strips padding positions when attention_mask is
        present, returning position_ids shorter than inputs_embeds (padded_len). With
        right-padding + causal attention, valid tokens never attend to padding tokens
        regardless, so dropping attention_mask is equivalent and avoids the shape mismatch.
        """
        cache_keys = kwargs.pop("cosmos_video_cache_keys", None)
        probe_step = kwargs.pop("_probe_step", None)
        probe_tag = kwargs.pop("_probe_tag", None)
        forward_keys = self._forward_keys
        if kwargs.get("labels_are_next_token_targets") and "labels_are_next_token_targets" not in forward_keys:
            raise ValueError(f"{type(self.model).__name__} does not support pre-aligned next-token targets")
        filtered = {k: v for k, v in kwargs.items() if k in forward_keys}
        if not self._logged_dropped_forward_keys and len(filtered) != len(kwargs):
            dropped = sorted(set(kwargs) - forward_keys)
            log.info(f"HFModel: dropping non-forward batch keys {dropped} before {type(self.model).__name__}.forward")
            self._logged_dropped_forward_keys = True
        if self.hf_config.model_type in {"nemotron_vl", "nemotron_siglip2"}:
            filtered.pop("attention_mask", None)
        filtered["use_cache"] = False
        maybe_dump_pre_forward(self.model, filtered, probe_step, probe_tag)
        cache = self._cosmos_validation_video_feature_cache
        self._cosmos_validation_video_cache_active = (
            cache is not None and not self.training and not torch.is_grad_enabled()
        )
        self._cosmos_validation_video_cache_keys = cache_keys
        try:
            out = self.model(**filtered)
        finally:
            self._cosmos_validation_video_cache_keys = None
            self._cosmos_validation_video_cache_active = False
        return out if isinstance(out, (Qwen35CaptionLoss, FusedWeightedCEOutput)) else out.logits
