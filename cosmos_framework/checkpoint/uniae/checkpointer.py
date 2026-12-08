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

"""Tokenizer-local checkpoint loader overrides.

This keeps tokenizer-specific resume semantics out of core ``imaginaire``.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import queue
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed.checkpoint.state_dict import get_model_state_dict

from cosmos_framework.checkpoint.dcp import (
    AsyncMode,
    CheckpointLoadSource,
    DistributedCheckpointer,
    SaveDone,
    checkpoint_structure_mismatch,
)
from cosmos_framework.checkpoint.serialization import Checkpointer as BaseCheckpointer
from cosmos_framework.checkpoint.uniae.checkpoint_io import (
    get_model_state_keys,
    load_local_torch_checkpoint,
    load_torch_checkpoint,
    load_torch_checkpoint_from_easy_io_backend,
    validate_rq_checkpoint_depth,
)
from cosmos_framework.checkpoint.uniae.checkpoint_optimizer import _OptimizerDcpLoadProxy
from cosmos_framework.checkpoint.uniae.u0_checkpoint import (
    validate_completed_u0_package,
    validate_u0_checkpoint_payload,
)
from cosmos_framework.contracts.state import ModelStatePort
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.device import to
from cosmos_framework.runtime.io import easy_io, object_store
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.timers import timer

if TYPE_CHECKING:
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig


TOKENIZER_ACCEPTED_CHECKPOINT_MARKER = "tokenizer_latest_accepted_checkpoint.json"
TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE = "tokenizer_acceptance.json"
TOKENIZER_CONFIG_SHA256_ENV = "TOKENIZER_CONFIG_SHA256"
TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV = "TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256"
TOKENIZER_SOURCE_TREE_SHA256_ENV = "TOKENIZER_SOURCE_TREE_SHA256"
_TOKENIZER_CHECKPOINT_ACCEPTANCE_SCHEMA_VERSION = 1


def _release_legacy_checkpoint_host_memory() -> None:
    """Return transient legacy-checkpoint allocations before DataLoader forks."""
    gc.collect()
    try:
        process_libc = ctypes.CDLL(None)
    except OSError:
        return
    malloc_trim = getattr(process_libc, "malloc_trim", None)
    if malloc_trim is None:
        return
    malloc_trim.argtypes = [ctypes.c_size_t]
    malloc_trim.restype = ctypes.c_int
    malloc_trim(0)


# The structure check lives with the shared async checkpointer (`dcp.checkpoint_structure_mismatch`), which rebuilds
# its own staging template the same way.
def _checkpoint_structure_mismatch(source: Any, companion: Any, *, path: str = "root") -> str | None:
    """Return the first container mismatch that prevents pinned-buffer reuse (the shared check, kept under this
    module's name because the typing-contract scope and the pinned-staging tests address it here)."""
    return checkpoint_structure_mismatch(source, companion, path=path)


def _validate_required_shape_compatible_model_keys(
    model: ModelStatePort,
    checkpoint_state: dict[str, Any],
    *,
    key_patterns: list[str],
    checkpoint_path: str,
) -> None:
    """Reject configured checkpoint tensors whose destination shapes differ.

    Missing keys remain valid for partial warm starts such as the S1 bootstrap,
    but a checkpoint that contains an older topology for a protected component
    must never silently leave that component freshly initialized.
    """
    if not key_patterns:
        return
    invalid_patterns = [pattern for pattern in key_patterns if not isinstance(pattern, str) or not pattern]
    if invalid_patterns:
        raise ValueError(
            "checkpoint.required_shape_compatible_model_key_patterns must contain only non-empty strings; "
            f"got {invalid_patterns!r}."
        )

    current_state = model.state_dict()
    mismatches: list[str] = []
    for key, checkpoint_value in checkpoint_state.items():
        if key not in current_state or not any(key.startswith(pattern) for pattern in key_patterns):
            continue
        current_value = current_state[key]
        checkpoint_shape = getattr(checkpoint_value, "shape", None)
        current_shape = getattr(current_value, "shape", None)
        if checkpoint_shape != current_shape:
            mismatches.append(f"{key}: checkpoint {checkpoint_shape}, model {current_shape}")

    if mismatches:
        raise RuntimeError(f"Protected model shape mismatch in checkpoint {checkpoint_path}: " + "; ".join(mismatches))


def _validate_required_u0_package(
    config_checkpoint: Any,
    checkpoint_path: str,
    *,
    resume: bool,
) -> dict[str, Any] | None:
    """Validate a production U0 warm start on rank zero and share its manifest."""
    require_complete_u0 = bool(getattr(config_checkpoint, "require_complete_u0", False))
    if resume or not require_complete_u0:
        return None
    if checkpoint_path.startswith("s3://"):
        raise RuntimeError("Completed U0 validation currently requires a local immutable checkpoint package.")
    expected_digest = getattr(config_checkpoint, "required_u0_checkpoint_sha256", "")
    expected_metadata = getattr(config_checkpoint, "required_u0_metadata", {})
    if not isinstance(expected_metadata, Mapping):
        raise TypeError("checkpoint.required_u0_metadata must be a mapping.")

    validation_result: dict[str, Any] | None = None
    if distributed.get_rank() == 0:
        try:
            validation_result = {
                "manifest": validate_completed_u0_package(
                    Path(checkpoint_path),
                    expected_checkpoint_sha256=expected_digest,
                    expected_metadata=expected_metadata,
                ),
                "error": None,
            }
        except Exception as error:  # noqa: BLE001 - every rank must receive the same fail-closed result.
            validation_result = {
                "manifest": None,
                "error": f"{type(error).__name__}: {error}",
            }
    validation_result = distributed.broadcast_object(validation_result, src=0)
    if not isinstance(validation_result, dict):
        raise RuntimeError("Rank-zero U0 package validation returned an invalid result.")
    validation_error = validation_result.get("error")
    if validation_error is not None:
        raise RuntimeError(f"Required U0 package validation failed: {validation_error}")
    manifest = validation_result.get("manifest")
    if not isinstance(manifest, dict):
        raise RuntimeError("Required U0 package validation did not return a manifest.")
    return manifest


class TokenizerCheckpointer(BaseCheckpointer):
    """Tokenizer-specific checkpointer with explicit bootstrap-resume controls."""

    def __init__(self, config_checkpoint: CheckpointConfig, config_job: JobConfig, callbacks: Any) -> None:
        super().__init__(config_checkpoint, config_job, callbacks)
        self.config_checkpoint = config_checkpoint
        self.load_path_overrides_resume = getattr(config_checkpoint, "load_path_overrides_resume", False)
        self.keys_not_to_resume = getattr(config_checkpoint, "keys_not_to_resume", [])

    def _build_save_state_dict(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
    ) -> dict[str, Any]:
        """Build the tokenizer checkpoint payload.

        Tokenizer offline evaluators load EMA weights from a dedicated top-level
        ``ema`` entry. Keep the existing ``model`` payload intact for training
        resume, and also persist ``model.ema.state_dict()`` explicitly when EMA
        tracking is enabled.
        """
        state_dict: dict[str, Any] = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "grad_scaler": grad_scaler.state_dict(),
            "iteration": iteration,
        }
        ema_model = getattr(model, "ema", None)
        if ema_model is not None:
            state_dict["ema"] = ema_model.state_dict()
        return to(state_dict, device="cpu", copy=True)

    def save(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
    ) -> None:
        """Save tokenizer checkpoints, including EMA weights for offline eval."""
        self.callbacks.on_save_checkpoint_start(model, iteration)

        checkpoint_file = f"iter_{iteration:09}.pt"

        if distributed.get_rank() == 0:
            state_dict = self._build_save_state_dict(model, optimizer, scheduler, grad_scaler, iteration)
            self.callbacks.on_save_checkpoint(model, state_dict=state_dict)
            if self.save_thread:
                self.save_thread.join()
            self.save_thread = threading.Thread(
                target=self._save_worker_object_store if self.save_to_object_store else self._save_worker_local,
                daemon=False,
                args=(state_dict, checkpoint_file, distributed.get_rank()),
            )
            self.save_thread.start()

        self.callbacks.on_save_checkpoint_end(model=None, iteration=iteration)

    @timer("checkpoint loading")
    def load(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        """Load model and optional training state from local or object-store checkpoints."""
        self.callbacks.on_load_checkpoint_start(model)

        load_backend = "local"
        warm_start = False
        if self.load_path and self.load_path_overrides_resume:
            latest_checkpoint_file, latest_backend = self._read_latest_checkpoint_reference()
            if self.load_training_state and latest_checkpoint_file is not None and latest_backend is not None:
                log.warning(
                    "Explicit tokenizer training-state resume is overriding the latest same-run checkpoint "
                    f"{latest_checkpoint_file!r} on backend {latest_backend!r} and will restart from "
                    f"{self.load_path!r}. Set checkpoint.load_path_overrides_resume=False when using "
                    "auto-resubmit for continuation jobs."
                )
            checkpoint_path = self.load_path
            load_backend = self._resolve_explicit_load_backend(checkpoint_path)
            warm_start = True
            resume = self.load_training_state
            only_resume_scheduler = self.only_load_scheduler_state
        else:
            latest_checkpoint_file, latest_backend = self._read_latest_checkpoint_reference()
            if latest_checkpoint_file is not None and latest_backend is not None:
                checkpoint_dir = (
                    self.checkpoint_dir_object_store if latest_backend == "object_store" else self.checkpoint_dir_local
                )
                checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint_file)
                load_backend = latest_backend
                resume = True
                only_resume_scheduler = True
            elif self.load_path:
                checkpoint_path = self.load_path
                load_backend = self._resolve_explicit_load_backend(checkpoint_path)
                warm_start = True
                resume = self.load_training_state
                only_resume_scheduler = self.only_load_scheduler_state
            else:
                checkpoint_path = None
                resume = False
                only_resume_scheduler = False

        if checkpoint_path is not None:
            if warm_start and self.keys_not_to_resume:
                raise ValueError(
                    "keys_not_to_resume is not supported for legacy tokenizer .pt checkpoints; "
                    "use a DCP checkpoint or clear the exclusions."
                )
            self._check_checkpoint_exists(checkpoint_path, backend=load_backend)
            u0_manifest = _validate_required_u0_package(
                self.config_checkpoint,
                checkpoint_path,
                resume=resume,
            )
            state_dict = self._load_checkpoint_state_dict(checkpoint_path, backend=load_backend)
            if u0_manifest is not None:
                validate_u0_checkpoint_payload(state_dict, u0_manifest)
            self.callbacks.on_load_checkpoint(model, state_dict=state_dict)
            log.info("- Loading the model...")
            validate_rq_checkpoint_depth(
                model,
                state_dict["model"],
                checkpoint_path=checkpoint_path,
            )
            _validate_required_shape_compatible_model_keys(
                model,
                state_dict["model"],
                key_patterns=getattr(
                    self.config_checkpoint,
                    "required_shape_compatible_model_key_patterns",
                    [],
                ),
                checkpoint_path=checkpoint_path,
            )
            model.load_state_dict(state_dict["model"], strict=self.strict_resume)
            if resume or only_resume_scheduler:
                iteration = state_dict["iteration"]
                assert scheduler is not None
                log.info("- Loading the scheduler...")
                scheduler.load_state_dict(state_dict["scheduler"])
                scheduler.last_epoch = iteration
            else:
                iteration = 0
            if resume:
                assert optimizer is not None
                assert grad_scaler is not None
                log.info("- Loading the optimizer...")
                optimizer.load_state_dict(state_dict["optimizer"])
                log.info("- Loading the gradient scaler...")
                grad_scaler.load_state_dict(state_dict["grad_scaler"])
                log.success(f"Done with loading the checkpoint (iteration {iteration}).")
            else:
                log.success("Done with loading the checkpoint.")
        else:
            iteration = 0
            log.info("Training from scratch.")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.callbacks.on_load_checkpoint_end(model, iteration=iteration, checkpoint_path=checkpoint_path)
        return iteration

    def _resolve_explicit_load_backend(self, checkpoint_path: str) -> str:
        """Infer backend for an explicit checkpoint path."""
        if os.path.isabs(checkpoint_path) or checkpoint_path.startswith("."):
            return "local"
        if os.path.exists(checkpoint_path):
            return "local"
        if self.load_from_object_store:
            return "object_store"
        return "local"

    def _get_resume_object_store_client(self) -> object_store.ObjectStore | None:
        """Return the object-store client used for auto-resume lookups."""
        if self.load_from_object_store:
            return self.object_store_loader
        if self.save_to_object_store:
            return self.object_store_saver
        return None

    def _read_latest_checkpoint_reference(self) -> tuple[str | None, str | None]:
        """Find the latest checkpoint marker and storage backend."""
        candidates: list[tuple[str, str]] = []
        if self.load_from_object_store:
            candidates.append(("object_store", self.checkpoint_dir_object_store))
        candidates.append(("local", self.checkpoint_dir_local))
        if not self.load_from_object_store and self.save_to_object_store:
            candidates.append(("object_store", self.checkpoint_dir_object_store))

        object_store_client = self._get_resume_object_store_client()
        seen_backends: set[str] = set()
        for backend, checkpoint_dir in candidates:
            if backend in seen_backends:
                continue
            seen_backends.add(backend)
            latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.txt")
            if backend == "local":
                if os.path.isfile(latest_path):
                    with open(latest_path, encoding="utf-8") as file:
                        return file.read().strip(), backend
                continue
            if object_store_client is not None and object_store_client.object_exists(key=latest_path):
                return object_store_client.load_object(key=latest_path, type="text").strip(), backend
        return None, None

    def _load_checkpoint_state_dict(self, checkpoint_path: str, backend: str) -> dict[str, Any]:
        """Load checkpoint state from local disk or object store."""
        if backend == "object_store":
            object_store_client = self._get_resume_object_store_client()
            if object_store_client is None:
                raise FileNotFoundError(
                    f"Object-store checkpoint requested without a configured client: {checkpoint_path}"
                )
            log.info(f"Loading checkpoint (object store): {checkpoint_path}")
            if hasattr(object_store_client, "easy_io_backend") and hasattr(object_store_client, "_translate_key"):
                state_dict = load_torch_checkpoint_from_easy_io_backend(
                    object_store_client.easy_io_backend,
                    object_store_client._translate_key(key=checkpoint_path),
                    map_location=lambda storage, loc: storage,
                )
            else:
                state_dict = object_store_client.load_object(key=checkpoint_path, type="torch")
            log.success(f"Complete loading checkpoint (object store): {checkpoint_path}")
            return state_dict

        log.info(f"Loading checkpoint (local): {checkpoint_path}")
        state_dict = load_torch_checkpoint(checkpoint_path, map_location=lambda storage, loc: storage)
        log.success(f"Complete loading checkpoint (local): {checkpoint_path}")
        return state_dict

    def _check_checkpoint_exists(self, checkpoint_path: str, backend: str | None = None) -> None:
        """Validate that the checkpoint exists on the chosen backend."""
        effective_backend = backend or ("object_store" if self.load_from_object_store else "local")
        if effective_backend == "object_store":
            object_store_client = self._get_resume_object_store_client()
            if object_store_client is None or not object_store_client.object_exists(key=checkpoint_path):
                raise FileNotFoundError(f"File not found (object store): {checkpoint_path}")
            return
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"File not found (local): {checkpoint_path}")


class TokenizerDistributedCheckpointer(DistributedCheckpointer):
    """Tokenizer DCP checkpointer with legacy ``.pt`` warm-start support."""

    def __init__(self, config_checkpoint: CheckpointConfig, config_job: JobConfig, callbacks: Any) -> None:
        self.require_tokenizer_acceptance_marker = bool(
            getattr(config_checkpoint, "require_tokenizer_acceptance_marker", False)
        )
        super().__init__(config_checkpoint, config_job, callbacks)
        self.load_path_overrides_resume = getattr(config_checkpoint, "load_path_overrides_resume", False)
        self._dcp_resume_selection: tuple[set[str], CheckpointLoadSource | None] | None = None

    @staticmethod
    def _require_lowercase_sha256(value: Any, *, field_name: str) -> str:
        """Return a validated lowercase SHA256 used by checkpoint acceptance."""
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise RuntimeError(f"Tokenizer checkpoint acceptance {field_name} must be a lowercase SHA256 digest.")
        return value

    @classmethod
    def _validate_tokenizer_acceptance_payload(cls, payload: Any) -> dict[str, Any]:
        """Validate the complete durable-checkpoint acceptance marker."""
        if not isinstance(payload, dict):
            raise RuntimeError("Tokenizer checkpoint acceptance marker must contain a JSON object.")
        required_fields = {
            "checkpoint_directory",
            "config_sha256",
            "dataloader_state_sha256",
            "iteration",
            "schema_version",
            "source_tree_sha256",
        }
        if set(payload) != required_fields:
            raise RuntimeError(
                "Tokenizer checkpoint acceptance marker fields do not match the required schema: "
                f"fields={sorted(payload)}."
            )
        schema_version = payload["schema_version"]
        if isinstance(schema_version, bool) or schema_version != _TOKENIZER_CHECKPOINT_ACCEPTANCE_SCHEMA_VERSION:
            raise RuntimeError(
                "Tokenizer checkpoint acceptance marker has an unsupported schema version: "
                f"schema_version={schema_version!r}."
            )
        iteration = payload["iteration"]
        if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 1:
            raise RuntimeError("Tokenizer checkpoint acceptance iteration must be a positive integer.")
        checkpoint_directory = payload["checkpoint_directory"]
        expected_checkpoint_directory = f"iter_{iteration:09d}"
        if checkpoint_directory != expected_checkpoint_directory:
            raise RuntimeError(
                "Tokenizer checkpoint acceptance directory does not match its iteration: "
                f"directory={checkpoint_directory!r}, expected={expected_checkpoint_directory!r}."
            )
        return {
            "checkpoint_directory": checkpoint_directory,
            "config_sha256": cls._require_lowercase_sha256(payload["config_sha256"], field_name="config_sha256"),
            "dataloader_state_sha256": cls._require_lowercase_sha256(
                payload["dataloader_state_sha256"], field_name="dataloader_state_sha256"
            ),
            "iteration": iteration,
            "schema_version": schema_version,
            "source_tree_sha256": cls._require_lowercase_sha256(
                payload["source_tree_sha256"], field_name="source_tree_sha256"
            ),
        }

    @staticmethod
    def _serialize_tokenizer_acceptance_payload(payload: Mapping[str, Any]) -> str:
        """Return the canonical on-disk encoding for one acceptance marker."""
        return json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"

    def _load_tokenizer_acceptance_marker(self, path: str) -> tuple[dict[str, Any], str]:
        """Load and validate one marker from the same-run save backend."""
        source = self._same_job_load_source(path)
        try:
            serialized = easy_io.load(source.path, backend_key=source.backend_key)
        except Exception as error:
            raise RuntimeError(f"Unable to read tokenizer checkpoint acceptance marker {path}: {error}") from error
        return self._parse_tokenizer_acceptance_marker(serialized, path)

    def _parse_tokenizer_acceptance_marker(self, serialized: Any, path: str) -> tuple[dict[str, Any], str]:
        """Decode and validate one marker's content (RuntimeError when it is not a valid, canonical marker)."""
        try:
            payload = json.loads(serialized)
        except Exception as error:
            raise RuntimeError(f"Unable to read tokenizer checkpoint acceptance marker {path}: {error}") from error
        validated = self._validate_tokenizer_acceptance_payload(payload)
        canonical = self._serialize_tokenizer_acceptance_payload(validated)
        if serialized != canonical:
            raise RuntimeError(f"Tokenizer checkpoint acceptance marker is not canonically encoded: {path}.")
        return validated, serialized

    def publish_tokenizer_checkpoint_acceptance(self, receipt: Mapping[str, Any]) -> None:
        """Publish the latest checkpoint only after its exact save-success receipt is durable."""
        if not self.require_tokenizer_acceptance_marker:
            return
        schema_version = receipt.get("schema_version")
        rank = receipt.get("rank")
        iteration = receipt.get("iteration")
        if isinstance(schema_version, bool) or schema_version != _TOKENIZER_CHECKPOINT_ACCEPTANCE_SCHEMA_VERSION:
            raise RuntimeError("Tokenizer checkpoint receipt has an unsupported schema version.")
        if isinstance(rank, bool) or rank != 0:
            raise RuntimeError("Only tokenizer rank zero may publish checkpoint acceptance.")
        if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 1:
            raise RuntimeError("Tokenizer checkpoint receipt iteration must be a positive integer.")
        marker = self._validate_tokenizer_acceptance_payload(
            {
                "checkpoint_directory": f"iter_{iteration:09d}",
                "config_sha256": receipt.get("config_sha256"),
                "dataloader_state_sha256": receipt.get("dataloader_state_sha256"),
                "iteration": iteration,
                "schema_version": schema_version,
                "source_tree_sha256": receipt.get("source_tree_sha256"),
            }
        )
        serialized = self._serialize_tokenizer_acceptance_payload(marker)
        checkpoint_marker_path = os.path.join(
            self.save_dirname,
            marker["checkpoint_directory"],
            TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE,
        )
        checkpoint_marker_source = self._same_job_load_source(checkpoint_marker_path)
        if easy_io.exists(checkpoint_marker_source.path, backend_key=checkpoint_marker_source.backend_key):
            _, existing_serialized = self._load_tokenizer_acceptance_marker(checkpoint_marker_path)
            if existing_serialized != serialized:
                raise RuntimeError(
                    "Tokenizer checkpoint already has a different immutable acceptance marker: "
                    f"{checkpoint_marker_path}."
                )
        else:
            easy_io.dump(serialized, checkpoint_marker_path, backend_key=self.save_s3_backend_key)
            _, persisted_serialized = self._load_tokenizer_acceptance_marker(checkpoint_marker_path)
            if persisted_serialized != serialized:
                raise RuntimeError(
                    f"Tokenizer checkpoint acceptance marker failed read-after-write: {checkpoint_marker_path}."
                )

        latest_marker_path = os.path.join(self.save_dirname, TOKENIZER_ACCEPTED_CHECKPOINT_MARKER)
        easy_io.dump(serialized, latest_marker_path, backend_key=self.save_s3_backend_key)
        _, latest_serialized = self._load_tokenizer_acceptance_marker(latest_marker_path)
        if latest_serialized != serialized:
            raise RuntimeError(f"Tokenizer latest accepted checkpoint failed read-after-write: {latest_marker_path}.")

    def _mark_save_started(self, checkpoint_file: str, components: list[str]) -> None:
        """Retire the acceptance of a checkpoint that this run fell back from, before saving into it again.

        After a fallback resume the run can save into the directory of the rejected checkpoint again. Its old,
        immutable acceptance marker would otherwise either block the new acceptance or vouch for the half-written
        replacement. First the latest-accepted marker is pointed back at the checkpoint this run resumed from
        (copied from that checkpoint's own marker), then the old per-checkpoint marker is removed. A kill at any
        point leaves the latest-accepted marker naming a checkpoint whose own marker agrees with it. Without a
        fallback (nothing safer to point at) the markers are left as they are.
        """
        if self.require_tokenizer_acceptance_marker and distributed.is_rank0():
            self._retire_acceptance_before_resave(checkpoint_file)
        super()._mark_save_started(checkpoint_file, components)

    def _retire_acceptance_before_resave(self, checkpoint_file: str) -> None:
        backend_key = self.save_s3_backend_key if self.save_to_object_store else None
        own = os.path.join(self.save_dirname, checkpoint_file, TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE)
        resumed = getattr(self, "resumed_checkpoint_path", None)
        if not resumed:
            return
        resumed_name = os.path.basename(str(resumed).rstrip("/"))
        if resumed_name == checkpoint_file:
            return
        latest_path = os.path.join(self.save_dirname, TOKENIZER_ACCEPTED_CHECKPOINT_MARKER)
        latest, _ = self._load_tokenizer_acceptance_marker(latest_path)
        if latest["checkpoint_directory"] == checkpoint_file:
            _, resumed_serialized = self._load_tokenizer_acceptance_marker(
                os.path.join(self.save_dirname, resumed_name, TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE)
            )
            easy_io.dump(resumed_serialized, latest_path, backend_key=self.save_s3_backend_key)
            log.warning(f"Re-saving {checkpoint_file}: latest accepted checkpoint is {resumed_name} again.")
        if easy_io.exists(own, backend_key=backend_key):
            log.warning(f"Re-saving {checkpoint_file}: removing its earlier tokenizer acceptance marker {own}.")
            easy_io.remove(own, backend_key=backend_key)

    def _extra_checkpoint_problem(self, candidate: CheckpointLoadSource) -> str | None:
        """With acceptance markers required, a checkpoint (the accepted latest one or a fallback) is only used if it
        carries its own valid acceptance marker with the same config and source identity as the accepted latest."""
        if not self.require_tokenizer_acceptance_marker:
            return None
        path = os.path.join(candidate.path, TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE)
        if not easy_io.exists(path, backend_key=candidate.backend_key):
            return f"no {TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE}"
        # Only a marker that is missing or damaged makes the checkpoint unusable. A storage error (network,
        # credentials) is raised, as for every other part of the check: it says nothing about this checkpoint.
        markers = []
        for marker_path in (path, os.path.join(self.save_dirname, TOKENIZER_ACCEPTED_CHECKPOINT_MARKER)):
            source = self._same_job_load_source(marker_path)
            try:
                serialized = easy_io.load(source.path, backend_key=source.backend_key)
            except (FileNotFoundError, ValueError) as error:  # missing, or content that does not decode
                return f"tokenizer acceptance marker unusable ({error})"
            try:
                markers.append(self._parse_tokenizer_acceptance_marker(serialized, marker_path)[0])
            except RuntimeError as error:
                return f"tokenizer acceptance marker unusable ({error})"
        marker, latest = markers
        if marker["config_sha256"] != latest["config_sha256"]:
            return f"tokenizer acceptance config_sha256 {marker['config_sha256']} differs from the accepted latest"
        # The same source trees the latest-accepted selection allows: the latest's own, this launch's, or the one
        # this launch declares compatible (a checkpoint from before a source migration).
        allowed_trees = {
            latest["source_tree_sha256"],
            os.environ.get(TOKENIZER_SOURCE_TREE_SHA256_ENV, ""),
            os.environ.get(TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV, ""),
        } - {""}
        if marker["source_tree_sha256"] not in allowed_trees:
            return f"tokenizer acceptance source_tree_sha256 {marker['source_tree_sha256']} is not this launch's or compatible"
        if marker["checkpoint_directory"] != os.path.basename(candidate.path.rstrip("/")):
            return "tokenizer acceptance marker names another checkpoint directory"
        # The acceptance covers the dataloader state (dataloader_state_sha256), which resume must restore: the
        # per-rank pickles have to be there (the base check then requires every rank and a complete stream).
        try:
            pickles = list(
                easy_io.list_dir_or_file(
                    os.path.join(candidate.path, "dataloader"), list_dir=False, backend_key=candidate.backend_key
                )
            )
        except FileNotFoundError:
            pickles = []
        if not pickles:
            return "accepted tokenizer checkpoint has no dataloader state"
        return None

    def _read_latest_checkpoint_file(self) -> str | None:
        """Select only a checkpoint explicitly accepted by the tokenizer save callback."""
        if not self.require_tokenizer_acceptance_marker:
            return super()._read_latest_checkpoint_file()
        generic_latest = super()._read_latest_checkpoint_file()
        latest_marker_path = os.path.join(self.save_dirname, TOKENIZER_ACCEPTED_CHECKPOINT_MARKER)
        latest_marker_source = self._same_job_load_source(latest_marker_path)
        if not easy_io.exists(latest_marker_source.path, backend_key=latest_marker_source.backend_key):
            if generic_latest is not None:
                raise RuntimeError(
                    "A generic latest checkpoint exists without a tokenizer acceptance marker; refusing speculative "
                    f"resume from {generic_latest!r}."
                )
            return None

        marker, marker_serialized = self._load_tokenizer_acceptance_marker(latest_marker_path)
        expected_config_sha256 = self._require_lowercase_sha256(
            os.environ.get(TOKENIZER_CONFIG_SHA256_ENV, ""),
            field_name=TOKENIZER_CONFIG_SHA256_ENV,
        )
        expected_source_tree_sha256 = self._require_lowercase_sha256(
            os.environ.get(TOKENIZER_SOURCE_TREE_SHA256_ENV, ""),
            field_name=TOKENIZER_SOURCE_TREE_SHA256_ENV,
        )
        if marker["config_sha256"] != expected_config_sha256:
            raise RuntimeError(
                "Tokenizer accepted checkpoint config identity does not match this launch: "
                f"checkpoint={marker['config_sha256']}, current={expected_config_sha256}."
            )
        if marker["source_tree_sha256"] != expected_source_tree_sha256:
            compatible_source_tree_sha256 = os.environ.get(
                TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV,
                "",
            )
            if compatible_source_tree_sha256:
                compatible_source_tree_sha256 = self._require_lowercase_sha256(
                    compatible_source_tree_sha256,
                    field_name=TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV,
                )
            if marker["source_tree_sha256"] != compatible_source_tree_sha256:
                raise RuntimeError(
                    "Tokenizer accepted checkpoint source identity does not match this launch: "
                    f"checkpoint={marker['source_tree_sha256']}, current={expected_source_tree_sha256}."
                )
            log.warning(
                "Selecting an explicitly compatible tokenizer checkpoint source tree: "
                f"checkpoint={marker['source_tree_sha256']}, current={expected_source_tree_sha256}."
            )
        checkpoint_marker_path = os.path.join(
            self.save_dirname,
            marker["checkpoint_directory"],
            TOKENIZER_CHECKPOINT_ACCEPTANCE_FILE,
        )
        checkpoint_marker_source = self._same_job_load_source(checkpoint_marker_path)
        if not easy_io.exists(checkpoint_marker_source.path, backend_key=checkpoint_marker_source.backend_key):
            # The accepted checkpoint lost its own marker (or its directory): hand it to the resume resolver, which
            # rejects it (_extra_checkpoint_problem) and falls back to an earlier accepted checkpoint.
            log.warning(f"Tokenizer accepted checkpoint has no per-checkpoint marker {checkpoint_marker_path}.")
            return str(marker["checkpoint_directory"])
        try:
            _, checkpoint_marker_serialized = self._load_tokenizer_acceptance_marker(checkpoint_marker_path)
        except RuntimeError as error:
            # An unreadable marker (e.g. cut short) is handled like a missing one: the resolver rejects the
            # checkpoint and falls back.
            log.warning(f"Tokenizer accepted checkpoint marker is unusable: {error}")
            return str(marker["checkpoint_directory"])
        if checkpoint_marker_serialized != marker_serialized:
            raise RuntimeError(
                "Tokenizer latest accepted checkpoint disagrees with its immutable per-checkpoint marker: "
                f"{checkpoint_marker_path}."
            )
        if generic_latest != marker["checkpoint_directory"]:
            log.warning(
                "Ignoring generic latest checkpoint because it is not the last tokenizer-accepted checkpoint: "
                f"generic={generic_latest!r}, accepted={marker['checkpoint_directory']!r}."
            )
        return str(marker["checkpoint_directory"])

    def _checkpoint_async_with_pinned_memory(
        self,
        checkpoint_file: str,
        state_dict: dict[str, tuple[Any, str]],
    ) -> None:
        """Rebuild a stale staging template before delegating to the async DCP saver.

        Optimizer state is created lazily, so a later checkpoint can contain a
        different nested key set even within one training process. PyTorch's
        pinned-memory copier requires an identical container structure and raises
        ``CompanionMismatch`` otherwise. The previous async save has already been
        joined by the shared ``save`` method, so replacing only the staging
        template here cannot affect a checkpoint still in flight.
        """
        if self.cpu_offload_state_dict is not None:
            mismatch = _checkpoint_structure_mismatch(state_dict, self.cpu_offload_state_dict)
            if mismatch is not None:
                log.warning(
                    "Rebuilding tokenizer async checkpoint staging memory because its state structure changed: "
                    f"{mismatch}"
                )
                self.cpu_offload_state_dict = None
        # The shared DCP implementation copies on a dedicated CUDA stream and
        # synchronizes only that stream. Order it behind the training stream so
        # the snapshot cannot race queued optimizer or EMA updates.
        self.staging_stream.wait_stream(torch.cuda.current_stream())
        super()._checkpoint_async_with_pinned_memory(checkpoint_file, state_dict)

    def poll_async_checkpoint_completion(self) -> bool:
        """Publish a completed async save receipt without blocking the trainer."""
        if self.async_mode != AsyncMode.ASYNC_WITH_PINNED_MEM or not self.checkpoint_in_progress:
            return False
        try:
            save_done = self.mp_queue_recv.get_nowait()
        except queue.Empty:
            return False
        if not isinstance(save_done, SaveDone):
            self.checkpoint_in_progress = False
            raise RuntimeError(
                "Tokenizer asynchronous checkpoint completion queue returned an invalid payload: "
                f"{type(save_done).__name__}."
            )
        log.info(f"Received checkpoint save result without blocking training: {save_done}")
        self.checkpoint_in_progress = False
        if not save_done.succeeded:
            raise RuntimeError("Asynchronous tokenizer checkpoint save failed. Exiting...")
        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_success(
                iteration=save_done.iteration,
                elapsed_time=save_done.elapsed_time,
            )
        return True

    def wait_for_async_checkpoint_completion(self) -> bool:
        """Publish any in-flight save receipt before entering a long callback phase."""
        if self.async_mode != AsyncMode.ASYNC_WITH_PINNED_MEM or not self.checkpoint_in_progress:
            return False
        self._wait_for_previous_async_checkpoint()
        return True

    def _is_legacy_torch_checkpoint(self, checkpoint_path: str | None) -> bool:
        """Return whether ``checkpoint_path`` points at a legacy tokenizer torch checkpoint."""
        return bool(checkpoint_path and checkpoint_path.endswith(".pt"))

    def _resolve_legacy_checkpoint_path(self, checkpoint_path: str) -> str:
        """Resolve object-store checkpoint keys to an explicit URI for safe torch loading."""
        if checkpoint_path.startswith("s3://"):
            return checkpoint_path
        if os.path.isabs(checkpoint_path) or checkpoint_path.startswith(".") or os.path.exists(checkpoint_path):
            return checkpoint_path
        if self.load_from_object_store:
            return f"s3://{self.config_checkpoint.load_from_object_store.bucket}/{checkpoint_path}"
        return checkpoint_path

    def _uses_explicit_local_dcp_checkpoint(self) -> bool:
        """Return whether the selected explicit DCP path must use filesystem readers."""
        checkpoint_path = self.load_path
        if not checkpoint_path or self._is_legacy_torch_checkpoint(checkpoint_path):
            return False
        is_local_path = (
            os.path.isabs(checkpoint_path) or checkpoint_path.startswith(".") or os.path.exists(checkpoint_path)
        )
        if not is_local_path:
            return False
        if self.load_path_overrides_resume:
            return True

        # Auto-resubmitted jobs must prefer a same-run checkpoint. Only use the
        # local bootstrap when the configured resume backend has no latest marker.
        return self._read_latest_checkpoint_file() is None

    def _load_explicit_local_dcp_checkpoint(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        grad_scaler: torch.amp.GradScaler | None,
    ) -> int:
        """Load a local DCP override even when object-store bootstrap is configured."""
        load_from_object_store = self.load_from_object_store
        load_s3_backend_key = self.load_s3_backend_key
        self.load_from_object_store = False
        self.load_s3_backend_key = None
        log.info(f"Loading explicit local DCP checkpoint with filesystem backend: {self.load_path}")
        try:
            return self._load_dcp_checkpoint(model, optimizer, scheduler, grad_scaler)
        finally:
            self.load_from_object_store = load_from_object_store
            self.load_s3_backend_key = load_s3_backend_key

    def _validate_selected_dcp_rq_depth(
        self,
        model: ModelStatePort,
        resume_selection: tuple[set[str], CheckpointLoadSource | None],
    ) -> set[str] | None:
        """Validate strict key coverage and RQ depth for the selected DCP model component."""
        resume_keys, source = resume_selection
        if source is None or "model" not in resume_keys:
            return None

        model_checkpoint_path = os.path.join(source.path, "model")
        metadata = self.get_storage_reader(model_checkpoint_path, source).read_metadata()
        raw_checkpoint_model_keys = set(metadata.state_dict_metadata)
        skip_patterns = self.config_checkpoint.keys_to_skip_loading if source.warm_start else []
        checkpoint_model_keys = raw_checkpoint_model_keys
        if skip_patterns:
            checkpoint_model_keys = {
                key for key in checkpoint_model_keys if not any(pattern in key for pattern in skip_patterns)
            }

        get_ignored_historical_rq_ema_keys = getattr(model, "get_ignored_historical_rq_ema_keys", None)
        if callable(get_ignored_historical_rq_ema_keys):
            checkpoint_model_keys = checkpoint_model_keys.difference(
                get_ignored_historical_rq_ema_keys(checkpoint_model_keys)
            )
        get_ignored_historical_validation_metric_keys = getattr(
            model,
            "get_ignored_historical_validation_metric_keys",
            None,
        )
        if callable(get_ignored_historical_validation_metric_keys):
            checkpoint_model_keys = checkpoint_model_keys.difference(
                get_ignored_historical_validation_metric_keys(checkpoint_model_keys)
            )

        model_state_keys = get_model_state_keys(model)
        validate_rq_checkpoint_depth(
            model,
            raw_checkpoint_model_keys,
            checkpoint_path=model_checkpoint_path,
            model_keys=model_state_keys,
        )

        if self.config_checkpoint.strict_resume:
            # Use the same normalized state-dict namespace as ModelWrapper in
            # the shared DCP loader. The planner detects missing tensors and
            # shape mismatches, but it cannot see checkpoint-only metadata.
            expected_model_keys = set(get_model_state_dict(model))
            if skip_patterns:
                expected_model_keys = {
                    key for key in expected_model_keys if not any(pattern in key for pattern in skip_patterns)
                }
            unexpected_checkpoint_keys = sorted(checkpoint_model_keys - expected_model_keys)
            missing_checkpoint_keys = sorted(expected_model_keys - checkpoint_model_keys)
            if unexpected_checkpoint_keys or missing_checkpoint_keys:
                raise ValueError(
                    f"Strict DCP model key mismatch for checkpoint {model_checkpoint_path}: "
                    f"{len(missing_checkpoint_keys)} missing model key(s) "
                    f"(sample: {missing_checkpoint_keys[:10]}) and "
                    f"{len(unexpected_checkpoint_keys)} unexpected checkpoint key(s) "
                    f"(sample: {unexpected_checkpoint_keys[:10]})."
                )
        return checkpoint_model_keys

    def _load_dcp_checkpoint(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        grad_scaler: torch.amp.GradScaler | None,
    ) -> int:
        """Validate tokenizer topology before delegating to the shared DCP loader."""
        resume_selection = self.keys_to_resume_during_load()
        checkpoint_model_keys = self._validate_selected_dcp_rq_depth(model, resume_selection)
        resume_keys, source = resume_selection
        optimizer_for_load: torch.optim.Optimizer | _OptimizerDcpLoadProxy | None = optimizer
        if source is not None and "optim" in resume_keys:
            if optimizer is None:
                raise ValueError("Optimizer is required to resume tokenizer DCP training state.")
            if source.warm_start and self.config_checkpoint.keys_to_skip_loading:
                raise ValueError(
                    "Tokenizer DCP optimizer resume cannot combine load_training_state=True with "
                    "keys_to_skip_loading; partial optimizer-state binding is undefined."
                )
            optimizer_checkpoint_path = os.path.join(source.path, "optim")
            optimizer_for_load = _OptimizerDcpLoadProxy(
                optimizer,
                metadata_loader=lambda: self.get_storage_reader(optimizer_checkpoint_path, source).read_metadata(),
                dedup_transport=self.config_checkpoint.dcp_load_dedup,
            )
        override_ema_loaded_state_keys = getattr(model, "override_ema_loaded_state_keys", None)
        self._dcp_resume_selection = resume_selection
        try:
            if checkpoint_model_keys is not None and callable(override_ema_loaded_state_keys):
                with override_ema_loaded_state_keys(checkpoint_model_keys):
                    iteration = super().load(model, optimizer_for_load, scheduler, grad_scaler)  # type: ignore[arg-type]
            else:
                iteration = super().load(model, optimizer_for_load, scheduler, grad_scaler)  # type: ignore[arg-type]
        finally:
            self._dcp_resume_selection = None
        initialize_missing_ema_buffers = getattr(model, "initialize_missing_ema_buffers", None)
        if (
            checkpoint_model_keys is not None
            and not callable(override_ema_loaded_state_keys)
            and callable(initialize_missing_ema_buffers)
        ):
            initialize_missing_ema_buffers(checkpoint_model_keys)
        return iteration

    def _explicit_dcp_resume_keys(self, source: CheckpointLoadSource) -> set[str]:
        """Return checkpoint components requested for an explicit DCP path."""
        if self.load_training_state:
            resume_keys = set(self.CHECKPOINT_KEYS)
        else:
            resume_keys = {"model"}
            if self.only_load_scheduler_state:
                resume_keys.add("scheduler")
        return self._filter_resume_keys(resume_keys, self.CHECKPOINT_KEYS, source)

    def _resolve_explicit_remote_dcp_checkpoint(self, checkpoint_path: str) -> str:
        """Resolve a remote run root while preserving an explicit ``s3://`` URI."""
        if re.search(r"/checkpoints/iter_\d{9}/?$", checkpoint_path):
            return checkpoint_path

        run_path = checkpoint_path.rstrip("/")
        latest_checkpoint_path = os.path.join(run_path, "checkpoints/latest_checkpoint.txt")
        if easy_io.exists(latest_checkpoint_path, backend_key=self.load_s3_backend_key):
            checkpoint_file = easy_io.load(
                latest_checkpoint_path,
                backend_key=self.load_s3_backend_key,
            ).strip()
            return f"{run_path}/checkpoints/{checkpoint_file}"

        log.warning(f"Latest checkpoint file {latest_checkpoint_path} not found, load from {run_path}")
        return run_path

    def keys_to_resume_during_load(self) -> tuple[set[str], CheckpointLoadSource | None]:
        """Select same-run or explicit DCP state without rewriting qualified paths."""
        if self._dcp_resume_selection is not None:
            return self._dcp_resume_selection
        if not self.load_path or self._is_legacy_torch_checkpoint(self.load_path):
            return super().keys_to_resume_during_load()

        checkpoint_path = str(self.load_path)
        if not self.load_path_overrides_resume:
            if not checkpoint_path.startswith("s3://"):
                return super().keys_to_resume_during_load()

            latest_checkpoint_file = self._read_latest_checkpoint_file()
            if latest_checkpoint_file is not None:
                # Use save_dirname: latest_checkpoint.txt is written to the save location. The same completeness
                # check and fallback as the base class (an unusable pointer target falls back to an earlier one).
                source = self._complete_same_job_source(latest_checkpoint_file)
                resume_keys = self._filter_resume_keys(set(self.CHECKPOINT_KEYS), self.CHECKPOINT_KEYS, source)
                return resume_keys, source

            checkpoint_path = self._resolve_explicit_remote_dcp_checkpoint(checkpoint_path)
            source = self._warm_start_load_source(checkpoint_path)
            return self._explicit_dcp_resume_keys(source), source

        if (
            self.load_s3_backend_key
            and not checkpoint_path.startswith("s3://")
            and not os.path.isabs(checkpoint_path)
            and not os.path.exists(checkpoint_path)
        ):
            checkpoint_path = f"s3://{self.config_checkpoint.load_from_object_store.bucket}/{checkpoint_path}"

        source = self._warm_start_load_source(checkpoint_path)
        return self._explicit_dcp_resume_keys(source), source

    def _select_legacy_checkpoint_for_load(self) -> tuple[CheckpointLoadSource | None, bool, bool]:
        """Select a legacy ``.pt`` checkpoint when bootstrap or migration requires it."""
        if self.load_path and self.load_path_overrides_resume and self._is_legacy_torch_checkpoint(self.load_path):
            return (
                self._warm_start_load_source(self._resolve_legacy_checkpoint_path(self.load_path)),
                self.load_training_state,
                self.only_load_scheduler_state,
            )

        latest_checkpoint_file = self._read_latest_checkpoint_file()
        if latest_checkpoint_file is not None and self._is_legacy_torch_checkpoint(latest_checkpoint_file):
            return self._same_job_load_source(os.path.join(self.save_dirname, latest_checkpoint_file)), True, False

        if latest_checkpoint_file is None and self.load_path and self._is_legacy_torch_checkpoint(self.load_path):
            return (
                self._warm_start_load_source(self._resolve_legacy_checkpoint_path(self.load_path)),
                self.load_training_state,
                self.only_load_scheduler_state,
            )

        return None, False, False

    def _load_legacy_torch_checkpoint(
        self,
        checkpoint_source: CheckpointLoadSource | str,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        grad_scaler: torch.amp.GradScaler | None,
        *,
        resume: bool,
        only_resume_scheduler: bool,
    ) -> int:
        """Load a legacy tokenizer ``.pt`` checkpoint before future DCP saves."""
        source = (
            checkpoint_source
            if isinstance(checkpoint_source, CheckpointLoadSource)
            else self._warm_start_load_source(checkpoint_source)
        )
        if source.warm_start and self.keys_not_to_resume:
            raise ValueError(
                "keys_not_to_resume is not supported for legacy tokenizer .pt checkpoints; "
                "use a DCP checkpoint or clear the exclusions."
            )
        checkpoint_path = source.path
        u0_manifest = _validate_required_u0_package(
            self.config_checkpoint,
            checkpoint_path,
            resume=resume,
        )
        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint_start(model)

        log.info(f"Loading legacy tokenizer checkpoint: {checkpoint_path}")
        if os.path.isfile(checkpoint_path):
            # The U0 bootstrap is large and workers use fork. Loading it through
            # an anonymous BytesIO buffer makes every later worker inherit those
            # allocator pages. File-backed mmap avoids that copy-on-write source.
            state_dict = load_local_torch_checkpoint(
                checkpoint_path,
                map_location=lambda storage, loc: storage,
                mmap=True,
            )
        else:
            state_dict = load_torch_checkpoint(
                checkpoint_path,
                map_location=lambda storage, loc: storage,
                s3_credential=(
                    source.object_store.credentials
                    if source.uses_object_store and checkpoint_path.startswith("s3://")
                    else None
                ),
            )
        if u0_manifest is not None:
            validate_u0_checkpoint_payload(state_dict, u0_manifest)

        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint(model, state_dict=state_dict)

        log.info("- Loading the model...")
        model_state = state_dict["model"] if "model" in state_dict else state_dict
        validate_rq_checkpoint_depth(
            model,
            model_state,
            checkpoint_path=checkpoint_path,
        )
        _validate_required_shape_compatible_model_keys(
            model,
            model_state,
            key_patterns=getattr(
                self.config_checkpoint,
                "required_shape_compatible_model_key_patterns",
                [],
            ),
            checkpoint_path=checkpoint_path,
        )
        model.load_state_dict(model_state, strict=self.strict_resume)

        if resume or only_resume_scheduler:
            iteration = state_dict["iteration"]
            if scheduler is None:
                raise ValueError("Scheduler is required to resume legacy tokenizer checkpoint state.")
            log.info("- Loading the scheduler...")
            scheduler.load_state_dict(state_dict["scheduler"])
            scheduler.last_epoch = iteration
        else:
            iteration = 0

        if resume:
            if optimizer is None or grad_scaler is None:
                raise ValueError("Optimizer and grad scaler are required to resume legacy tokenizer checkpoint state.")
            log.info("- Loading the optimizer...")
            optimizer.load_state_dict(state_dict["optimizer"])
            log.info("- Loading the gradient scaler...")
            grad_scaler.load_state_dict(state_dict["grad_scaler"])
            log.success(f"Done with loading the legacy checkpoint (iteration {iteration}).")
        else:
            log.success("Done with loading the legacy checkpoint.")

        # Persistent tokenizer workers are forked only after this method
        # returns. Drop every transient checkpoint reference and trim the host
        # allocator first so 30+ workers per rank cannot inherit the U0 payload.
        del model_state
        del state_dict
        _release_legacy_checkpoint_host_memory()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint_end(model, iteration=iteration, checkpoint_path=checkpoint_path)
        return iteration

    @timer("checkpoint loading")
    def load(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        """Load legacy bootstrap checkpoints or delegate DCP checkpoints to the base implementation."""
        if self._uses_explicit_local_dcp_checkpoint():
            return self._load_explicit_local_dcp_checkpoint(model, optimizer, scheduler, grad_scaler)

        source, resume, only_resume_scheduler = self._select_legacy_checkpoint_for_load()
        if source is not None:
            return self._load_legacy_torch_checkpoint(
                source,
                model,
                optimizer,
                scheduler,
                grad_scaler,
                resume=resume,
                only_resume_scheduler=only_resume_scheduler,
            )
        return self._load_dcp_checkpoint(model, optimizer, scheduler, grad_scaler)
