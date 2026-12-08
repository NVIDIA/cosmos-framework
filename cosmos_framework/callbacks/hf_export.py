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

"""HFExportCallback: export VLM DCP checkpoints to HuggingFace safetensors format.

Design notes
------------
- Hooks into ``on_save_checkpoint`` (called by DistributedCheckpointer.save() before I/O).
- All ranks participate in the weight-gather phase (DTensor.full_tensor() all-gathers).
- Rank 0 accumulates CPU tensors, writes shards, and uploads — other ranks exit early.
- File I/O and upload run in a background thread on rank 0 to avoid blocking training.
- Worker exceptions are stored in ``_worker_exception`` and re-raised on the next
  checkpoint or at train end, so failures are never silently swallowed.
- Controlled entirely via ``config.checkpoint.hf_export`` (HFExportConfig).

Phase 2+ note
-------------
Weight parameters are iterated via ``model.model.model.named_parameters()`` where
``model.model`` is the ``HFModel`` wrapper and ``model.model.model`` is the underlying
HuggingFace transformer.  Parameter names are already HF-native — no weight_mapper
remapping is required.
"""

import os
import threading
from typing import Any

import torch

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.checkpoint.formats.huggingface import (
    _do_save_and_upload,
    _gather_weights,
    _safetensors_save_file,
    _save_and_upload,
    _upload_to_hf_hub,
)
from cosmos_framework.parallelism.context import is_rank0
from cosmos_framework.runtime.logging import log

# Map string dtype names (as stored in ParallelismConfig.precision) to torch dtypes.
_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
}


class HFExportCallback(Callback):
    """Export VLM weights to HuggingFace-compatible safetensors after each DCP checkpoint.

    Enabled / configured via ``config.checkpoint.hf_export`` (HFExportConfig).  Disabled
    by default — add this callback and set ``hf_export.enabled = True`` to activate.

    Exports written to::

        {job.path_local}/hf_exports/iter_{iteration:09d}/
            00000.safetensors
            ...
            model.safetensors.index.json
            config.json
            tokenizer.json   (if tokenizer can be loaded from model_name_or_path)

    Optionally uploads to:
    - S3 (``hf_export.upload_to_object_store``)
    - HuggingFace Hub (``hf_export.hf_repo_id``)

    Args:
        dtype: Export weight dtype (e.g. ``"bfloat16"``).  Use
            ``"${model.config.precision}"`` in the Hydra callback config to
            inherit from the training precision.
    """

    # HuggingFace convention: max 4 GB per shard file.
    _MAX_SHARD_BYTES: int = 4 * 1024**3

    def __init__(self, dtype: str = "bfloat16") -> None:
        self._export_dtype: torch.dtype | None = _DTYPE_MAP.get(dtype)
        self._current_iteration: int = 0
        self._export_thread: threading.Thread | None = None
        # Stores any exception raised inside the background worker so it can be
        # re-raised on the main thread at the next checkpoint or train end.
        self._worker_exception: BaseException | None = None

    # ------------------------------------------------------------------
    # Callback hooks
    # ------------------------------------------------------------------

    def on_save_checkpoint_start(self, model: Any, iteration: int = 0) -> None:
        self._current_iteration = iteration

    def on_save_checkpoint(self, model: Any, state_dict: dict[str, Any]) -> None:
        hf_cfg = self.config.checkpoint.hf_export
        if not hf_cfg.enabled:
            return

        iteration = self._current_iteration
        if iteration % hf_cfg.export_every_n != 0:
            return

        # Deferred import to avoid circular dependency at module load time.
        from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline as VLMModel

        if not isinstance(model, VLMModel):
            # The legacy vlm/train.py path passes model_parts: list[nn.Module] (raw HF
            # models without the VLMModel attribute structure).  HF export requires the
            # VLMModel wrapper, which is only available via the unified scripts/train.py path.
            if isinstance(model, list):
                log.warning(
                    "[HFExportCallback] Received model_parts (list) instead of VLMModel. "
                    "HF export requires the unified training path (scripts/train.py). Skipping."
                )
            else:
                log.warning(
                    "[HFExportCallback] model is not VLMModel (got %s); skipping HF export.",
                    type(model).__name__,
                )
            return

        if _safetensors_save_file is None:
            raise ImportError("safetensors is required for HFExportCallback. Install it with: pip install safetensors")

        output_dir = os.path.join(self.config.job.path_local, "hf_exports", f"iter_{iteration:09d}")

        # ----------------------------------------------------------------
        # Phase 1 (all ranks): gather sharded parameters into CPU chunks.
        # full_tensor() is a collective operation — all ranks must participate.
        # ----------------------------------------------------------------
        cpu_chunks, manifest, total_size = self._gather_weights(model)

        # ----------------------------------------------------------------
        # Phase 2 (rank 0, background thread): file I/O + optional upload.
        # ----------------------------------------------------------------
        if not is_rank0():
            return

        # Block on any still-running export from the previous checkpoint and
        # propagate any worker exception before starting a new export.
        if self._export_thread is not None and self._export_thread.is_alive():
            log.warning(
                "[HFExportCallback] Previous export thread still running; waiting before starting export for iter %d.",
                iteration,
            )
            self._export_thread.join()

        if self._worker_exception is not None:
            exc = self._worker_exception
            self._worker_exception = None
            raise RuntimeError(f"[HFExportCallback] Previous export failed with: {exc}") from exc

        self._export_thread = threading.Thread(
            target=self._save_and_upload,
            args=(cpu_chunks, manifest, total_size, model.hf_config, model.model_name_or_path, output_dir, iteration),
            daemon=True,
        )
        self._export_thread.start()

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        """Wait for the final export thread so the process does not exit prematurely."""
        if self._export_thread is not None and self._export_thread.is_alive():
            log.info("[HFExportCallback] Waiting for export thread to finish...")
            self._export_thread.join()
            log.info("[HFExportCallback] Export thread done.")

        if self._worker_exception is not None:
            exc = self._worker_exception
            self._worker_exception = None
            raise RuntimeError(f"[HFExportCallback] Export thread failed with: {exc}") from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    # The export implementation lives in cosmos_framework.checkpoint.formats.huggingface (OWNERSHIP_MAP M-2.14, RF-056 MR-O2
    # Q-125); each helper below delegates to it with this callback as ``self``.

    def _gather_weights(self, model: Any) -> tuple[list[dict[str, torch.Tensor]], dict[str, str], int]:
        return _gather_weights(self, model)

    def _save_and_upload(
        self,
        cpu_chunks: list[dict[str, torch.Tensor]],
        manifest: dict[str, str],
        total_size: int,
        hf_config: Any,
        model_name_or_path: str,
        output_dir: str,
        iteration: int,
    ) -> None:
        return _save_and_upload(
            self, cpu_chunks, manifest, total_size, hf_config, model_name_or_path, output_dir, iteration
        )

    def _do_save_and_upload(
        self,
        cpu_chunks: list[dict[str, torch.Tensor]],
        manifest: dict[str, str],
        total_size: int,
        hf_config: Any,
        model_name_or_path: str,
        output_dir: str,
        iteration: int,
    ) -> None:
        return _do_save_and_upload(
            self, cpu_chunks, manifest, total_size, hf_config, model_name_or_path, output_dir, iteration
        )

    @staticmethod
    def _upload_to_hf_hub(output_dir: str, repo_id: str, max_retries: int = 3) -> None:
        return _upload_to_hf_hub(output_dir, repo_id, max_retries)
