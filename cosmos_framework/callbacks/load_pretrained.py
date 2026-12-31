# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from __future__ import annotations

import torch

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.trainer.pipelines.base import PipelineBase


def _snapshot_filtered_reasoner_tensors(
    model: PipelineBase,
    key_filter: list[str],
) -> tuple[list[tuple[torch.nn.Module, str, bool, torch.Tensor]], bool]:
    """Clone resumed reasoner tensors matched by ``key_filter`` and report whether any reasoner tensor was omitted.

    Returns ``(saved_tensors, has_omitted_reasoner)``. When the model has no ``language_model`` attribute
    (e.g. non-MoT pipelines or test doubles), ``has_omitted_reasoner`` defaults to ``True`` so the callback
    delegates to ``model.load_pretrained_model_if_needed(has_resumable_checkpoint=False, ...)`` as before.
    """
    from torch.distributed.tensor import DTensor

    dcp_managed_keys: set[str] | None = None
    if isinstance(model, torch.nn.Module):
        from cosmos_framework.checkpoint.dcp import ModelWrapper

        dcp_managed_keys = set(ModelWrapper(model).state_dict().keys())
    elif callable(getattr(model, "state_dict", None)):
        dcp_managed_keys = set(model.state_dict().keys())

    candidates: list[tuple[torch.nn.Module, str, bool, torch.Tensor]] = []
    saw_reasoner_tensor = False
    has_omitted_reasoner = False
    for attr, prefix in (("net", "net."), ("net_ema", "net_ema.")):
        root = getattr(model, attr, None)
        lm = getattr(root, "language_model", None) if root is not None else None
        if not isinstance(lm, torch.nn.Module):
            continue
        persistent_keys = set(lm.state_dict().keys())
        for is_buffer, items in ((False, lm.named_parameters()), (True, lm.named_buffers())):
            for name, tensor in items:
                if is_buffer and name not in persistent_keys:
                    # Non-persistent buffers (e.g. RoPE inv_freq) are not saved/loaded by DCP or HF safetensors.
                    continue
                saw_reasoner_tensor = True
                clean = name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
                full_key = f"{prefix}language_model.{clean}"
                in_dcp = dcp_managed_keys is None or full_key in dcp_managed_keys
                if in_dcp and any(substr in full_key for substr in key_filter):
                    candidates.append((lm, name, is_buffer, tensor))
                else:
                    has_omitted_reasoner = True
    if not saw_reasoner_tensor:
        return [], True
    force_hf_reload = bool(getattr(getattr(model, "config", None), "exclude_reasoner_weights_from_checkpoint", False))
    if not has_omitted_reasoner and not force_hf_reload:
        # Every persistent reasoner tensor was already restored by DCP; skip HF re-seed and avoid cloning.
        return [], False
    saved = [
        (lm, name, is_buffer, (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().clone())
        for lm, name, is_buffer, tensor in candidates
    ]
    return saved, has_omitted_reasoner


def _restore_filtered_reasoner_tensors(
    saved: list[tuple[torch.nn.Module, str, bool, torch.Tensor]],
) -> None:
    """Restore snapshotted filtered reasoner tensors after HF re-seeding omitted reasoner weights."""
    from torch.distributed.tensor import DTensor

    with torch.no_grad():
        for lm, name, is_buffer, backup in saved:
            current = dict(lm.named_buffers())[name] if is_buffer else dict(lm.named_parameters())[name]
            local_target = current.to_local() if isinstance(current, DTensor) else current
            local_target.copy_(backup)


class LoadPretrained(Callback):
    """Load HF understanding-pathway weights after DCP resume, gated by checkpoint state.

    Decision table (config flags are *intent*; the runtime probes here decide):
      * Latest checkpoint exists in load dir → DCP loaded the full model. Skip HF load.
      * No latest checkpoint, ``load_path`` set → DCP loaded full model from warm-start.
        Reload HF understanding pathway (e.g. swap Qwen3-VL → Cosmos-Reason) but skip
        the understanding→generation copy.
      * Neither → fresh init: full HF load + understanding→generation copy.

    Reads ``self.config.checkpoint`` / ``self.config.job`` (injected by
    ``CallBackGroup`` after instantiate) to build a probe checkpointer.
    """

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        from cosmos_framework.checkpoint.dcp import DistributedCheckpointer

        probe = DistributedCheckpointer(self.config.checkpoint, self.config.job, callbacks=None, disable_async=True)
        raw_filter = getattr(self.config.checkpoint, "model_save_key_filter", None)
        key_filter = [str(s) for s in raw_filter] if raw_filter else []
        probe_has_resumable = probe.has_resumable_checkpoint()
        # Filtered checkpoints omit frozen base/reasoner weights outside `model_save_key_filter`, so same-job
        # resume still re-seeds omitted reasoner weights from HF. When all reasoner tensors are already covered
        # by `model_save_key_filter`, skip the redundant HF re-seed; when only a subset is covered, preserve the
        # DCP-restored filtered reasoner tensors across the HF re-seed of omitted reasoner weights.
        saved_filtered_reasoner: list[tuple[torch.nn.Module, str, bool, torch.Tensor]] = []
        if key_filter and probe_has_resumable:
            saved_filtered_reasoner, has_omitted_reasoner = _snapshot_filtered_reasoner_tensors(model, key_filter)
            has_resumable = not has_omitted_reasoner
        else:
            has_resumable = False if key_filter else probe_has_resumable
        model.load_pretrained_model_if_needed(
            has_resumable_checkpoint=has_resumable,
            has_load_path=probe.load_path is not None,
        )
        if saved_filtered_reasoner:
            _restore_filtered_reasoner_tensors(saved_filtered_reasoner)
