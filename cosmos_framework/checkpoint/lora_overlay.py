# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Streaming DCP overlay loader for trainable-only LoRA checkpoints over a frozen base.

A LoRA adapter trained over a frozen base is saved without the base weights, so inference needs two reads:
the base checkpoint, then the adapter checkpoint. This module does the second read. It streams the adapter
checkpoint (local directory or ``s3://``) into a model whose base is already loaded and whose
``LoraInjectedLinear`` modules are already injected (``model.config.lora_enabled=True``). The adapters stay
unmerged, and the adapter checkpoint is not copied to local disk first.

Supports both:
- Framework filtered checkpoints saved with ``CheckpointConfig.model_save_key_filter`` (e.g.
  ``["lora_", "expert_bias"]`` under ``net.*`` and ``net_ema.*``, with ``lora_metadata`` recorded in
  ``<iter>/checkpoint_complete.json``).
- Trainable-only DCP checkpoints from other writers that hold only ``net.*`` trainable LoRA tensors and
  persistent buffers (no ``net_ema.*`` and no ``lora_metadata``), for example a component-level save whose
  caller keeps only the trainable state.

By default the overlay refuses to produce a model that differs from what the checkpoint describes:
- every LoRA key of the model must be in the selected checkpoint namespace (``net`` or ``net_ema``) and the
  other way round (``plan_lora_overlay_keys``);
- every other key saved in that namespace (for example ``expert_bias``) must exist in the model and is loaded;
- recorded ``lora_metadata`` (rank, alpha, ``use_rslora``, adapter modules) must match the constructed model;
  a checkpoint without it loads with a warning and ``metadata_verified=False``
  (``validate_overlay_lora_metadata``);
- recorded ``base_checkpoint_path`` must match the loaded base checkpoint when ``base_checkpoint_path`` is
  supplied to ``load_lora_dcp_overlay`` (``validate_overlay_base_checkpoint``);
- adapters whose ``lora_B`` weights are all zero after the read are refused.

``load_lora_dcp_overlay`` returns a :class:`LoRAOverlaySummary` (what was read, from which namespace, whether
the metadata was verified) that the caller keeps as the load receipt.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    import torch

LoRAWeightsSource = Literal["auto", "net", "net_ema"]
LORA_WEIGHT_SOURCES: tuple[LoRAWeightsSource, ...] = ("auto", "net", "net_ema")


def normalize_target_modules(target_modules: str) -> str:
    """Validate and canonicalize a comma-separated LoRA target module list."""
    items = [item.strip() for item in target_modules.split(",") if item.strip()]
    if not items:
        raise ValueError("lora_target_modules must name at least one target module")
    if any("'" in item or '"' in item for item in items):
        raise ValueError(f"lora_target_modules must not contain quotes: {target_modules!r}")
    return ",".join(items)


def normalize_dcp_model_dir(checkpoint_path: str) -> str:
    """Normalize a checkpoint iteration directory to its DCP ``model`` subdirectory."""
    stripped = checkpoint_path.rstrip("/")
    if not stripped:
        raise ValueError("lora_checkpoint_path must be non-empty")
    if stripped.endswith("/model") or stripped == "model":
        return stripped
    return f"{stripped}/model"


def iteration_dir_from_model_dir(model_dir: str) -> str:
    """Return the iteration directory that owns ``model_dir`` (strips one trailing ``/model``)."""
    stripped = model_dir.strip().rstrip("/")
    if stripped == "model":
        return os.path.dirname(os.path.abspath(stripped))
    if stripped.endswith("/model"):
        return stripped[: -len("/model")]
    return stripped


def _canonicalize_checkpoint_iter_path(path: str, *, strip_model_suffix: bool = True) -> str:
    """Canonicalize a base checkpoint path to its iteration directory without collapsing URI keys."""
    stripped = path.strip().rstrip("/")
    if "://" in stripped:
        # Object-store keys preserve interior empty path segments (e.g. ``s3://bucket/x//iter_1`` and
        # ``s3://bucket/x/iter_1//model``); strip only a single ``/model`` component without collapsing slashes.
        if strip_model_suffix and stripped.endswith("/model"):
            return stripped[: -len("/model")]
        return stripped
    if strip_model_suffix and (stripped == "model" or os.path.basename(stripped) == "model"):
        parent_part = os.path.dirname(stripped) or "."
        return os.path.realpath(parent_part)
    return os.path.realpath(stripped)


@dataclass(frozen=True)
class LoRAOverlayConfig:
    """Configuration for overlaying a trainable-only LoRA DCP checkpoint onto a loaded base model.

    ``allow_full_checkpoint_overlay``, ``allow_zero_lora_b`` and ``allow_base_checkpoint_mismatch`` are
    programmatic-only controls and are intentionally not exposed on CLI/request schemas.
    """

    checkpoint_path: str | None = None
    credential_path: str | None = None
    weights_source: LoRAWeightsSource = "auto"
    rank: int | None = None
    alpha: float | None = None
    target_modules: str | None = None
    zero_init: bool = False
    allow_full_checkpoint_overlay: bool = False
    allow_zero_lora_b: bool = False
    allow_base_checkpoint_mismatch: bool = False

    def __post_init__(self) -> None:
        if self.weights_source not in LORA_WEIGHT_SOURCES:
            raise ValueError(f"lora_weights_source must be one of {LORA_WEIGHT_SOURCES}, got {self.weights_source!r}")
        has_checkpoint = bool(self.checkpoint_path and self.checkpoint_path.strip())
        if self.zero_init and has_checkpoint:
            raise ValueError("lora_zero_init=True cannot be combined with lora_checkpoint_path")
        if not self.zero_init and not has_checkpoint:
            raise ValueError("LoRAOverlayConfig requires either checkpoint_path or zero_init=True")
        if has_checkpoint and self.checkpoint_path is not None:
            object.__setattr__(self, "checkpoint_path", self.checkpoint_path.strip())
        if self.rank is not None:
            if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
                raise ValueError(f"lora_rank must be a positive integer, got {self.rank!r}")
        if self.alpha is not None:
            if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
                raise ValueError(f"lora_alpha must be a positive finite number, got {self.alpha!r}")
            alpha_float = float(self.alpha)
            if not math.isfinite(alpha_float) or alpha_float <= 0.0:
                raise ValueError(f"lora_alpha must be a positive finite number, got {self.alpha!r}")
            object.__setattr__(self, "alpha", alpha_float)
        if self.target_modules is not None:
            object.__setattr__(self, "target_modules", normalize_target_modules(self.target_modules))


@dataclass(frozen=True)
class LoRAOverlaySummary:
    """Auditable receipt attached to ``pipeline._lora_overlay_summary`` after LoRA overlay."""

    checkpoint_path: str | None
    model_path: str | None
    weights_source_requested: LoRAWeightsSource
    weights_source: Literal["net", "net_ema", "cold_zero_init"]
    lora_keys_loaded: int
    extra_keys_loaded: int
    lora_module_count: int
    lora_b_l2_norm: float
    metadata_verified: bool
    load_seconds: float
    base_verified: bool = False


def _parse_existing_override(opt: str) -> tuple[str, str] | None:
    if "=" not in opt:
        return None
    key, value = opt.split("=", 1)
    key = key.lstrip("+~").strip()
    return key, value.strip().strip("'\"")


def build_lora_experiment_opts(
    config: LoRAOverlayConfig,
    existing_opts: Sequence[str] = (),
) -> list[str]:
    """Build Hydra config overrides for pre-FSDP LoRA injection, rejecting conflicts with ``existing_opts``."""
    existing_map: dict[str, str] = {}
    for opt in existing_opts:
        parsed = _parse_existing_override(opt)
        if parsed is not None:
            existing_map[parsed[0]] = parsed[1]

    enabled_override = existing_map.get("model.config.lora_enabled")
    if enabled_override is not None and enabled_override.lower() == "false":
        raise ValueError(
            "Conflicting LoRA configuration: experiment_opts sets model.config.lora_enabled=False while "
            "lora_overlay is active."
        )

    opts: list[str] = ["model.config.lora_enabled=True"]
    if config.rank is not None:
        existing_rank = existing_map.get("model.config.lora_rank")
        if existing_rank is not None and existing_rank != str(config.rank):
            raise ValueError(
                f"Conflicting LoRA rank: experiment_opts has model.config.lora_rank={existing_rank!r} "
                f"while lora_overlay specifies rank={config.rank}."
            )
        opts.append(f"model.config.lora_rank={config.rank}")

    if config.alpha is not None:
        alpha_str = str(int(config.alpha)) if config.alpha.is_integer() else str(config.alpha)
        existing_alpha = existing_map.get("model.config.lora_alpha")
        if existing_alpha is not None:
            try:
                existing_alpha_val = float(existing_alpha)
            except ValueError:
                existing_alpha_val = float("nan")
            if not math.isclose(existing_alpha_val, config.alpha, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"Conflicting LoRA alpha: experiment_opts has model.config.lora_alpha={existing_alpha!r} "
                    f"while lora_overlay specifies alpha={config.alpha}."
                )
        opts.append(f"model.config.lora_alpha={alpha_str}")

    if config.target_modules is not None:
        existing_targets = existing_map.get("model.config.lora_target_modules")
        if existing_targets is not None and normalize_target_modules(existing_targets) != config.target_modules:
            raise ValueError(
                f"Conflicting LoRA target modules: experiment_opts has "
                f"model.config.lora_target_modules={existing_targets!r} while lora_overlay specifies "
                f"{config.target_modules!r}."
            )
        # Single-quote the comma-separated target list so Hydra parses it as one string literal.
        opts.append(f"model.config.lora_target_modules='{config.target_modules}'")

    return opts


def resolve_lora_source_namespace(
    metadata_keys: Iterable[str],
    weights_source: LoRAWeightsSource = "auto",
    *,
    prefer_ema: bool = True,
) -> tuple[Literal["net", "net_ema"], bool]:
    """Select ``('net', False)`` or ``('net_ema', True)`` from a LoRA DCP checkpoint's keys."""
    if weights_source not in LORA_WEIGHT_SOURCES:
        raise ValueError(f"lora_weights_source must be one of {LORA_WEIGHT_SOURCES}, got {weights_source!r}")
    keys = tuple(metadata_keys)
    has_net = any(key.startswith("net.") and "lora_" in key for key in keys)
    has_ema = any(key.startswith("net_ema.") and "lora_" in key for key in keys)

    if weights_source == "net":
        if not has_net:
            raise ValueError("Requested lora_weights_source='net', but checkpoint metadata has no 'net.*' LoRA keys")
        return "net", False
    if weights_source == "net_ema":
        if not has_ema:
            raise ValueError(
                "Requested lora_weights_source='net_ema', but checkpoint metadata has no 'net_ema.*' LoRA keys"
            )
        return "net_ema", True

    if has_ema and has_net:
        chosen: Literal["net", "net_ema"] = "net_ema" if prefer_ema else "net"
        log.info(
            f"LoRA overlay checkpoint contains both net.* and net_ema.* adapters; "
            f"weights_source='auto' selected {chosen!r} (prefer_ema={prefer_ema})."
        )
        return chosen, chosen == "net_ema"
    if has_ema:
        return "net_ema", True
    if has_net:
        return "net", False
    raise ValueError("LoRA overlay checkpoint metadata contains neither 'net.*' nor 'net_ema.*' LoRA keys")


def plan_lora_overlay_keys(
    model_state_keys: Iterable[str],
    metadata_keys: Iterable[str],
    source_namespace: Literal["net", "net_ema"],
    *,
    allow_full_checkpoint_overlay: bool = False,
    expected_key_filter: Sequence[str] | None = None,
    disallowed_base_keys: Iterable[str] | None = None,
) -> dict[str, list[str]]:
    """Validate and return the exact model state-dict keys to read from a LoRA DCP overlay.

    All model ``net.*lora_*`` keys must match 1:1 with the checkpoint's ``<source_namespace>.*lora_*``
    keys. By default (``allow_full_checkpoint_overlay=False``), every non-LoRA key saved under
    ``<source_namespace>.`` (for example router ``expert_bias`` or other keys saved by
    ``model_save_key_filter``) must exist in the model, match ``expected_key_filter`` when recorded, and
    must not overwrite frozen base weights (a full-model checkpoint is refused unless
    ``allow_full_checkpoint_overlay=True``).
    """
    if source_namespace not in ("net", "net_ema"):
        raise ValueError(f"source_namespace must be 'net' or 'net_ema', got {source_namespace!r}")

    model_keys = set(model_state_keys)
    meta_keys = set(metadata_keys)
    src_prefix = f"{source_namespace}."

    model_lora_keys = sorted(key for key in model_keys if "lora_" in key)
    if not model_lora_keys:
        raise ValueError("Model state dict contains no LoRA keys; ensure model.config.lora_enabled=True")
    non_net_lora = [key for key in model_lora_keys if not key.startswith("net.")]
    if non_net_lora:
        raise ValueError(f"Expected model LoRA keys under 'net.', found: {non_net_lora[:5]}")

    expected_src_lora = {src_prefix + key.removeprefix("net."): key for key in model_lora_keys}
    missing_lora = sorted(model_key for src_key, model_key in expected_src_lora.items() if src_key not in meta_keys)
    if missing_lora:
        raise ValueError(
            f"LoRA overlay checkpoint ({source_namespace}) is missing {len(missing_lora)} required model LoRA keys, "
            f"e.g. {missing_lora[:5]}"
        )

    src_namespace_keys = sorted(key for key in meta_keys if key.startswith(src_prefix))
    checkpoint_src_lora = {key for key in src_namespace_keys if "lora_" in key}
    unexpected_lora = sorted(checkpoint_src_lora - set(expected_src_lora))
    if unexpected_lora:
        raise ValueError(
            f"LoRA overlay checkpoint ({source_namespace}) has {len(unexpected_lora)} unexpected LoRA keys not in "
            f"model (check lora_target_modules), e.g. {unexpected_lora[:5]}"
        )

    extra_keys_to_load: list[str] = []
    non_lora_src_keys = [key for key in src_namespace_keys if "lora_" not in key]
    if allow_full_checkpoint_overlay:
        # Full-model LoRA checkpoints carry frozen base weights too; only overlay adapter keys and router bias.
        for src_key in non_lora_src_keys:
            model_key = "net." + src_key.removeprefix(src_prefix)
            if "expert_bias" in model_key and model_key in model_keys:
                extra_keys_to_load.append(model_key)
    else:
        lora_sibling_base_weights: set[str] = set()
        for lora_key in model_lora_keys:
            for suffix in (".lora_A.weight", ".lora_B.weight"):
                if lora_key.endswith(suffix):
                    lora_sibling_base_weights.add(lora_key[: -len(suffix)] + ".weight")

        if expected_key_filter:
            # Bidirectional filter verification in the resolved source namespace:
            # (1) every checkpoint key in this namespace (LoRA and non-LoRA alike) must match the filter, and
            # (2) every model key whose source-namespace name matches the filter must be present in the checkpoint.
            all_outside = [k for k in src_namespace_keys if not any(substr in k for substr in expected_key_filter)]
            if all_outside:
                raise ValueError(
                    f"LoRA overlay checkpoint ({source_namespace}) has {len(all_outside)} key(s) outside recorded "
                    f"model_save_key_filter={list(expected_key_filter)!r}, e.g. {all_outside[:5]}. "
                    "Pass allow_full_checkpoint_overlay=True if intentionally extracting LoRA adapters from a "
                    "full-model checkpoint."
                )
            expected_filtered_src = {
                src_prefix + model_key.removeprefix("net.")
                for model_key in model_keys
                if model_key.startswith("net.")
                and any(substr in (src_prefix + model_key.removeprefix("net.")) for substr in expected_key_filter)
            }
            missing_filtered = sorted(expected_filtered_src - meta_keys)
            if missing_filtered:
                raise ValueError(
                    f"LoRA overlay checkpoint ({source_namespace}) is missing {len(missing_filtered)} key(s) "
                    f"required by recorded model_save_key_filter={list(expected_key_filter)!r}, "
                    f"e.g. {missing_filtered[:5]}."
                )

        forbidden_base = set(lora_sibling_base_weights)
        if disallowed_base_keys is not None:
            for model_key in disallowed_base_keys:
                src_candidate = (
                    src_prefix + model_key.removeprefix("net.") if model_key.startswith("net.") else model_key
                )
                if expected_key_filter and any(substr in src_candidate for substr in expected_key_filter):
                    continue
                forbidden_base.add(model_key)

        unconsumed: list[str] = []
        base_overwrites: list[str] = []
        for src_key in non_lora_src_keys:
            model_key = "net." + src_key.removeprefix(src_prefix)
            if model_key not in model_keys:
                unconsumed.append(src_key)
                continue
            if model_key in forbidden_base:
                base_overwrites.append(src_key)
                continue
            extra_keys_to_load.append(model_key)
        if unconsumed:
            raise ValueError(
                f"LoRA overlay checkpoint ({source_namespace}) has {len(unconsumed)} unconsumed key(s) absent from "
                f"the target model, e.g. {unconsumed[:5]}. Pass allow_full_checkpoint_overlay=True if intentionally "
                "extracting LoRA adapters from a full-model checkpoint."
            )
        if base_overwrites:
            raise ValueError(
                f"LoRA overlay checkpoint ({source_namespace}) contains {len(base_overwrites)} frozen base "
                f"parameter(s) (e.g. {base_overwrites[:5]}), which would overwrite the loaded base model. "
                "Pass allow_full_checkpoint_overlay=True if intentionally extracting LoRA adapters from a full-model "
                "checkpoint."
            )

    extra_keys_to_load.sort()
    return {
        "lora_keys": model_lora_keys,
        "extra_keys": extra_keys_to_load,
        "selected_keys": [*model_lora_keys, *extra_keys_to_load],
    }


def _read_iteration_completion_marker(
    model_dir: str,
    credential_path: str | None,
    *,
    iter_dir: str | None = None,
) -> dict[str, Any] | None:
    """Read ``<iter>/checkpoint_complete.json`` for LoRA metadata verification.

    Refuses checkpoints with an active saving or deletion marker (``checkpoint_saving.json`` /
    ``wall_clock_deleting.json``). Returns ``None`` only when no completion marker exists (a checkpoint
    whose writer records none). A marker that exists but cannot be read, and any store error, is raised:
    treating it as "no metadata" would skip the rank / alpha / ``use_rslora`` check and could load
    adapters under the wrong scaling.
    """
    from cosmos_framework.checkpoint.dcp import COMPLETION_MARKER, DELETING_MARKER, SAVING_MARKER
    from cosmos_framework.runtime.io import easy_io

    resolved_iter = iter_dir if iter_dir is not None else iteration_dir_from_model_dir(model_dir)

    def _join_marker(name: str) -> str:
        return f"{resolved_iter}/{name}" if resolved_iter.startswith("s3://") else os.path.join(resolved_iter, name)

    backend_args = (
        {"backend": "s3", "s3_credential_path": credential_path or ""} if resolved_iter.startswith("s3://") else None
    )
    for bad_marker, reason in (
        (DELETING_MARKER, "deletion in progress"),
        (SAVING_MARKER, "incomplete save in progress"),
    ):
        if easy_io.exists(_join_marker(bad_marker), backend_args=backend_args):
            raise RuntimeError(
                f"Refusing to load LoRA overlay from {resolved_iter!r}: {reason} ({bad_marker} is present)."
            )

    marker_path = _join_marker(COMPLETION_MARKER)
    if not easy_io.exists(marker_path, backend_args=backend_args):
        return None
    content = easy_io.load(marker_path, file_format="json", backend_args=backend_args)
    if not isinstance(content, dict):
        raise ValueError(f"Completion marker {marker_path} is not a JSON object; cannot verify the LoRA metadata.")
    if "components" in content:
        components = content["components"]
        if not isinstance(components, list) or "model" not in components:
            raise ValueError(
                f"Completion marker {marker_path} does not list 'model' among completed components: {components!r}."
            )
    return content


def _open_overlay_storage_reader(
    model_path: str,
    credential_path: str | None,
    *,
    enable_gcs_patch_in_boto3: bool = False,
) -> Any:
    """Create the framework's restricted DCP storage reader for the adapter checkpoint (``s3://`` or local).

    Uses ``checkpoint.storage.filesystem.FileSystemReader`` (allow-listed unpickling) on local paths and
    ``checkpoint.storage.s3_filesystem.S3StorageReader`` on object-store paths, matching ``DistributedCheckpointer``.
    """
    from cosmos_framework.checkpoint.loading import _install_pathlib_pickle_compat
    from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader
    from cosmos_framework.checkpoint.storage.s3_filesystem import S3StorageReader

    _install_pathlib_pickle_compat()
    if model_path.startswith("s3://"):
        return S3StorageReader(
            credential_path=credential_path or "",
            path=model_path,
            enable_gcs_patch_in_boto3=enable_gcs_patch_in_boto3,
        )
    return FileSystemReader(model_path)


def validate_overlay_lora_metadata(
    network: torch.nn.Module,
    marker_content: dict[str, Any] | None,
    *,
    checkpoint_path: str,
) -> bool:
    """Verify saved ``lora_metadata`` (rank, alpha, use_rslora, modules) against the constructed model.

    Returns ``True`` when metadata was present and verified, or ``False`` (with a warning) when the
    checkpoint carries no ``lora_metadata`` key (its writer did not record it). Malformed present metadata
    raises ``ValueError`` instead of skipping verification.
    """
    from cosmos_framework.checkpoint.dcp import COMPLETION_MARKER
    from cosmos_framework.runtime.transforms.lora import extract_lora_metadata

    if marker_content is None or "lora_metadata" not in marker_content:
        log.warning(
            f"LoRA overlay checkpoint {checkpoint_path!r} has no lora_metadata in {COMPLETION_MARKER}; "
            "cannot verify lora_alpha or use_rslora from checkpoint metadata; relying on configured values."
        )
        return False

    saved_meta = marker_content["lora_metadata"]
    if not isinstance(saved_meta, dict):
        raise ValueError(
            f"Malformed lora_metadata in {COMPLETION_MARKER} for {checkpoint_path!r}: expected dict, "
            f"got {type(saved_meta).__name__}."
        )
    required_fields = ("rank", "alpha", "use_rslora", "adapter_modules")
    missing_fields = [field for field in required_fields if field not in saved_meta]
    if missing_fields:
        raise ValueError(
            f"Malformed lora_metadata in {COMPLETION_MARKER} for {checkpoint_path!r}: missing field(s) "
            f"{missing_fields}."
        )

    saved_rank = saved_meta["rank"]
    if isinstance(saved_rank, bool) or not isinstance(saved_rank, int) or saved_rank <= 0:
        raise ValueError(f"Malformed lora_metadata.rank for {checkpoint_path!r}: {saved_rank!r}.")
    saved_alpha = saved_meta["alpha"]
    if (
        isinstance(saved_alpha, bool)
        or not isinstance(saved_alpha, (int, float))
        or not math.isfinite(float(saved_alpha))
        or float(saved_alpha) <= 0.0
    ):
        raise ValueError(f"Malformed lora_metadata.alpha for {checkpoint_path!r}: {saved_alpha!r}.")
    saved_rslora = saved_meta["use_rslora"]
    if not isinstance(saved_rslora, bool):
        raise ValueError(f"Malformed lora_metadata.use_rslora for {checkpoint_path!r}: {saved_rslora!r}.")
    saved_modules = saved_meta["adapter_modules"]
    if not isinstance(saved_modules, list) or not all(isinstance(m, str) and m for m in saved_modules):
        raise ValueError(f"Malformed lora_metadata.adapter_modules for {checkpoint_path!r}: {saved_modules!r}.")

    current_meta = extract_lora_metadata(network)
    if current_meta is None:
        raise ValueError("Target network has no LoraInjectedLinear modules to match saved lora_metadata")

    if saved_rank != current_meta["rank"]:
        raise ValueError(
            f"LoRA rank mismatch for {checkpoint_path!r}: checkpoint recorded rank={saved_rank}, "
            f"model has rank={current_meta['rank']}."
        )
    if not math.isclose(float(saved_alpha), float(current_meta["alpha"]), rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(
            f"LoRA alpha mismatch for {checkpoint_path!r}: checkpoint recorded alpha={saved_alpha}, "
            f"model has alpha={current_meta['alpha']}."
        )
    if saved_rslora != bool(current_meta["use_rslora"]):
        raise ValueError(
            f"LoRA use_rslora mismatch for {checkpoint_path!r}: checkpoint recorded "
            f"use_rslora={saved_rslora}, model has use_rslora={current_meta['use_rslora']}."
        )
    if sorted(saved_modules) != current_meta["adapter_modules"]:
        raise ValueError(
            f"LoRA target module set mismatch for {checkpoint_path!r}: checkpoint has "
            f"{len(saved_modules)} modules vs model's {current_meta['adapter_module_count']}."
        )
    # Per-expert adapters of routed experts carry their own rank and alpha (see ``extract_lora_metadata``).
    saved_expert_modules = sorted(saved_meta.get("expert_adapter_modules") or [])
    current_expert_modules = list(current_meta.get("expert_adapter_modules") or [])
    if saved_expert_modules != current_expert_modules:
        raise ValueError(
            f"LoRA per-expert module set mismatch for {checkpoint_path!r}: checkpoint has "
            f"{len(saved_expert_modules)} routed-experts modules with adapters vs model's {len(current_expert_modules)}."
        )
    if saved_expert_modules:
        if int(saved_meta["expert_rank"]) != int(current_meta["expert_rank"]):
            raise ValueError(
                f"LoRA per-expert rank mismatch for {checkpoint_path!r}: checkpoint recorded "
                f"expert_rank={saved_meta['expert_rank']}, model has expert_rank={current_meta['expert_rank']}."
            )
        if not math.isclose(
            float(saved_meta["expert_alpha"]), float(current_meta["expert_alpha"]), rel_tol=1e-6, abs_tol=1e-9
        ):
            raise ValueError(
                f"LoRA per-expert alpha mismatch for {checkpoint_path!r}: checkpoint recorded "
                f"expert_alpha={saved_meta['expert_alpha']}, model has expert_alpha={current_meta['expert_alpha']}."
            )
    return True


def validate_overlay_kv_conversion(
    marker_content: dict[str, Any] | None,
    *,
    checkpoint_path: str,
    allow_mismatch: bool = False,
) -> bool:
    """Reject overlay checkpoints trained over a warm-start K/V-converted base unless waived."""
    from cosmos_framework.checkpoint.dcp import COMPLETION_MARKER

    if not isinstance(marker_content, dict) or "base_kv_conversion" not in marker_content:
        return True
    recorded_kv = marker_content["base_kv_conversion"]
    if not isinstance(recorded_kv, dict):
        raise ValueError(
            f"Malformed base_kv_conversion in {COMPLETION_MARKER} for {checkpoint_path!r}: {recorded_kv!r}."
        )
    needs_conversion = (
        recorded_kv.get("kv_init") is not None
        or bool(recorded_kv.get("expanded_kv_heads"))
        or bool(recorded_kv.get("initialized_kv_deltas"))
    )
    if needs_conversion:
        message = (
            f"LoRA overlay checkpoint {checkpoint_path!r} was trained with warm-start K/V conversion "
            f"({recorded_kv!r}), which inference overlay loading does not replay; materialize the "
            "converted base checkpoint before serving."
        )
        if allow_mismatch:
            log.warning(f"{message} Proceeding because allow_base_checkpoint_mismatch=True.")
            return False
        raise ValueError(message)
    return True


def capture_verified_base_fingerprint(
    base_checkpoint_path: str,
    *,
    credential_path: str | None = None,
    model_dir: str | None = None,
    strip_model_suffix: bool = True,
) -> str:
    """Verify a DCP base checkpoint has no active saving/deleting marker and return its lightweight fingerprint.

    When ``strip_model_suffix=False``, ``base_checkpoint_path`` is already a resolved iteration directory and
    is used directly without re-interpreting a trailing ``/model`` directory name as a component suffix.
    """
    import torch.distributed as dist

    from cosmos_framework.checkpoint.dcp import (
        DistributedCheckpointer,
        assert_dcp_checkpoint_not_in_flight,
        compute_dcp_checkpoint_fingerprint,
    )

    def _compute() -> str:
        base_iter_dir = _canonicalize_checkpoint_iter_path(base_checkpoint_path, strip_model_suffix=strip_model_suffix)
        assert_dcp_checkpoint_not_in_flight(base_iter_dir, credential_path=credential_path)
        return compute_dcp_checkpoint_fingerprint(base_iter_dir, credential_path=credential_path, model_dir=model_dir)

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return str(DistributedCheckpointer._run_rank0_and_broadcast(_compute))
    return _compute()


def validate_overlay_base_checkpoint(
    marker_content: dict[str, Any] | None,
    *,
    base_checkpoint_path: str | None,
    checkpoint_path: str,
    base_load_ema_to_reg: bool | None = None,
    base_is_safetensors: bool = False,
    base_path_is_iter_dir: bool = False,
    current_base_fingerprint: str | None = None,
    allow_mismatch: bool = False,
) -> bool:
    """Verify the marker's recorded base path, EMA namespace, and generation fingerprint against the loaded base.

    Returns ``True`` only when path, EMA namespace (when supplied), K/V conversion, and recorded
    ``base_checkpoint_fingerprint`` all match; returns ``False`` for legacy markers missing any of those
    records (or when ``allow_mismatch=True`` waives a mismatch with a warning). Malformed present fields
    raise ``ValueError``.
    """
    from cosmos_framework.checkpoint.dcp import COMPLETION_MARKER

    verified = validate_overlay_kv_conversion(
        marker_content,
        checkpoint_path=checkpoint_path,
        allow_mismatch=allow_mismatch,
    )

    def _validate_recorded_ema() -> bool:
        if base_load_ema_to_reg is None:
            if isinstance(marker_content, dict) and "base_load_ema_to_reg" in marker_content:
                if not isinstance(marker_content["base_load_ema_to_reg"], bool):
                    raise ValueError(
                        f"Malformed base_load_ema_to_reg in {COMPLETION_MARKER} for {checkpoint_path!r}: "
                        f"{marker_content['base_load_ema_to_reg']!r}."
                    )
            return True
        if not isinstance(marker_content, dict) or "base_load_ema_to_reg" not in marker_content:
            log.warning(
                f"LoRA overlay checkpoint {checkpoint_path!r} has no base_load_ema_to_reg in {COMPLETION_MARKER}; "
                f"cannot verify whether loaded base weights (load_ema_to_reg={base_load_ema_to_reg}) match training."
            )
            return False
        recorded_base_ema = marker_content["base_load_ema_to_reg"]
        if not isinstance(recorded_base_ema, bool):
            raise ValueError(
                f"Malformed base_load_ema_to_reg in {COMPLETION_MARKER} for {checkpoint_path!r}: {recorded_base_ema!r}."
            )
        if recorded_base_ema != base_load_ema_to_reg:
            message = (
                f"LoRA base weight namespace mismatch for {checkpoint_path!r}: adapter was trained on "
                f"base_load_ema_to_reg={recorded_base_ema}, but inference loaded base with "
                f"load_ema_to_reg={base_load_ema_to_reg}."
            )
            if allow_mismatch:
                log.warning(f"{message} Proceeding because allow_base_checkpoint_mismatch=True.")
                return False
            raise ValueError(message)
        return True

    def _validate_recorded_fingerprint() -> bool:
        if not isinstance(marker_content, dict) or "base_checkpoint_fingerprint" not in marker_content:
            return False
        recorded_fp = marker_content["base_checkpoint_fingerprint"]
        if not isinstance(recorded_fp, str) or not recorded_fp.strip():
            raise ValueError(
                f"Malformed base_checkpoint_fingerprint in {COMPLETION_MARKER} for {checkpoint_path!r}: {recorded_fp!r}."
            )
        if base_is_safetensors or current_base_fingerprint is None:
            reason = (
                "loaded base is a safetensors directory rather than a DCP base checkpoint"
                if base_is_safetensors
                else "no current DCP base fingerprint was provided"
            )
            message = (
                f"Cannot verify LoRA base_checkpoint_fingerprint={recorded_fp!r} for {checkpoint_path!r} "
                f"against {base_checkpoint_path!r}: {reason}."
            )
            if allow_mismatch:
                log.warning(f"{message} Proceeding because allow_base_checkpoint_mismatch=True.")
                return False
            raise ValueError(message)
        if recorded_fp != current_base_fingerprint:
            message = (
                f"LoRA base checkpoint generation mismatch for {checkpoint_path!r}: adapter recorded "
                f"base_checkpoint_fingerprint={recorded_fp!r}, but loaded base at {base_checkpoint_path!r} "
                f"has fingerprint={current_base_fingerprint!r}."
            )
            if allow_mismatch:
                log.warning(f"{message} Proceeding because allow_base_checkpoint_mismatch=True.")
                return False
            raise ValueError(message)
        return True

    if not base_checkpoint_path or not base_checkpoint_path.strip():
        _validate_recorded_ema()
        _validate_recorded_fingerprint()
        return False
    if marker_content is None or "base_checkpoint_path" not in marker_content:
        _validate_recorded_ema()
        _validate_recorded_fingerprint()
        log.warning(
            f"LoRA overlay checkpoint {checkpoint_path!r} has no base_checkpoint_path in {COMPLETION_MARKER}; "
            f"cannot verify it matches loaded base {base_checkpoint_path!r}."
        )
        return False

    recorded_base = marker_content["base_checkpoint_path"]
    if not isinstance(recorded_base, str) or not recorded_base.strip():
        raise ValueError(
            f"Malformed base_checkpoint_path in {COMPLETION_MARKER} for {checkpoint_path!r}: {recorded_base!r}."
        )

    recorded_canonical = _canonicalize_checkpoint_iter_path(recorded_base, strip_model_suffix=True)
    loaded_canonical = _canonicalize_checkpoint_iter_path(
        base_checkpoint_path, strip_model_suffix=not (base_is_safetensors or base_path_is_iter_dir)
    )
    if recorded_canonical != loaded_canonical:
        message = (
            f"LoRA base checkpoint mismatch for {checkpoint_path!r}: adapter was trained on "
            f"base_checkpoint_path={recorded_base!r} ({recorded_canonical!r}), "
            f"but loaded base checkpoint is {base_checkpoint_path!r} ({loaded_canonical!r})."
        )
        if allow_mismatch:
            log.warning(f"{message} Proceeding because allow_base_checkpoint_mismatch=True.")
            return False
        raise ValueError(message)

    if not _validate_recorded_ema():
        verified = False
    if not _validate_recorded_fingerprint():
        verified = False
    return verified


def load_lora_dcp_overlay(
    model: torch.nn.Module,
    config: LoRAOverlayConfig,
    *,
    base_checkpoint_path: str | None = None,
    base_load_ema_to_reg: bool | None = None,
    base_is_safetensors: bool = False,
    base_path_is_iter_dir: bool = False,
    base_checkpoint_fingerprint: str | None = None,
    base_credential_path: str | None = None,
    enable_gcs_patch_in_boto3: bool = False,
    prefer_ema: bool = True,
) -> LoRAOverlaySummary:
    """Stream a trainable-only LoRA DCP checkpoint directly into an already base-loaded model."""
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    from cosmos_framework.checkpoint.dcp import (
        CustomLoadPlanner,
        DistributedCheckpointer,
        ModelWrapper,
        _validate_model_save_key_filter,
        assert_dcp_checkpoint_not_in_flight,
        compute_dcp_checkpoint_fingerprint,
        resolve_dcp_iter_and_model_dirs,
    )
    from cosmos_framework.runtime.transforms.lora import count_lora_modules, lora_b_l2_norm

    if not config.checkpoint_path:
        raise ValueError("load_lora_dcp_overlay requires config.checkpoint_path to be set")

    started = time.time()
    net = getattr(model, "net", model)
    module_count = count_lora_modules(net)
    if module_count == 0:
        raise ValueError("Cannot overlay LoRA checkpoint onto a model with 0 LoraInjectedLinear modules")

    effective_credential = config.credential_path or base_credential_path
    fp_bracketed_by_caller = base_checkpoint_fingerprint is not None

    def _preflight_overlay() -> tuple[str, str, dict[str, Any] | None, str | None, str | None]:
        adapter_iter, resolved_model_path = resolve_dcp_iter_and_model_dirs(config.checkpoint_path)  # type: ignore[arg-type]
        adapter_fp_before: str | None = None
        if not resolved_model_path.startswith(("http://", "https://")):
            assert_dcp_checkpoint_not_in_flight(adapter_iter, credential_path=effective_credential)
            adapter_fp_before = compute_dcp_checkpoint_fingerprint(
                adapter_iter, credential_path=effective_credential, model_dir=resolved_model_path
            )
        m = _read_iteration_completion_marker(resolved_model_path, effective_credential, iter_dir=adapter_iter)
        live_base_fp = base_checkpoint_fingerprint
        base_is_http = bool(base_checkpoint_path and base_checkpoint_path.strip().startswith(("http://", "https://")))
        if (
            live_base_fp is None
            and base_checkpoint_path
            and base_checkpoint_path.strip()
            and not base_is_safetensors
            and not base_is_http
        ):
            base_iter = _canonicalize_checkpoint_iter_path(
                base_checkpoint_path, strip_model_suffix=not base_path_is_iter_dir
            )
            assert_dcp_checkpoint_not_in_flight(base_iter, credential_path=base_credential_path)
            if isinstance(m, dict) and "base_checkpoint_fingerprint" in m:
                recorded_base = m.get("base_checkpoint_path")
                path_matches = (
                    isinstance(recorded_base, str)
                    and bool(recorded_base.strip())
                    and _canonicalize_checkpoint_iter_path(recorded_base, strip_model_suffix=True) == base_iter
                )
                if path_matches or "base_checkpoint_path" not in m:
                    live_base_fp = compute_dcp_checkpoint_fingerprint(base_iter, credential_path=base_credential_path)
        return adapter_iter, resolved_model_path, m, adapter_fp_before, live_base_fp

    adapter_iter_dir, model_path, marker, adapter_fp_before, effective_base_fp = (
        DistributedCheckpointer._run_rank0_and_broadcast(_preflight_overlay)
    )

    base_verified = validate_overlay_base_checkpoint(
        marker,
        base_checkpoint_path=base_checkpoint_path,
        checkpoint_path=config.checkpoint_path,
        base_load_ema_to_reg=base_load_ema_to_reg,
        base_is_safetensors=base_is_safetensors,
        base_path_is_iter_dir=base_path_is_iter_dir,
        current_base_fingerprint=effective_base_fp,
        allow_mismatch=config.allow_base_checkpoint_mismatch,
    )
    if base_verified and not fp_bracketed_by_caller:
        log.warning(
            f"LoRA overlay for {config.checkpoint_path!r} ran without a caller-bracketed base-load fingerprint; "
            "marking base_verified=False."
        )
        base_verified = False
    metadata_verified = validate_overlay_lora_metadata(net, marker, checkpoint_path=config.checkpoint_path)
    expected_key_filter: list[str] | None = None
    if isinstance(marker, dict) and "model_save_key_filter" in marker:
        raw_filter = marker["model_save_key_filter"]
        if not isinstance(raw_filter, list):
            raise ValueError(
                f"Malformed model_save_key_filter in completion marker: expected list, got {raw_filter!r}."
            )
        expected_key_filter = _validate_model_save_key_filter(raw_filter) or None

    coord_dist = dist.is_available() and dist.is_initialized()
    preflight_error: BaseException | None = None
    storage_reader: Any = None
    resolved_source = ""
    use_ema = False
    plan: dict[str, list[str]] = {}
    wrapper = ModelWrapper(model)
    target_state: dict[str, Any] = {}
    try:
        storage_reader = _open_overlay_storage_reader(
            model_path,
            effective_credential,
            enable_gcs_patch_in_boto3=enable_gcs_patch_in_boto3,
        )
        dcp_metadata = storage_reader.read_metadata()
        resolved_source, use_ema = resolve_lora_source_namespace(
            dcp_metadata.state_dict_metadata.keys(),
            config.weights_source,
            prefer_ema=prefer_ema,
        )

        full_state = wrapper.state_dict()
        # Keep the frozen base-parameter guard active even when filter metadata is absent (legacy/component
        # checkpoints): persistent buffers (such as expert_bias) remain permitted, while non-LoRA base parameters
        # are refused unless explicitly listed by model_save_key_filter or allow_full_checkpoint_overlay=True.
        disallowed_base_keys = {
            f"net.{name.replace('_orig_mod.', '').replace('_checkpoint_wrapped_module.', '')}"
            for name, _ in net.named_parameters()
            if "lora_" not in name
        }
        plan = plan_lora_overlay_keys(
            full_state.keys(),
            dcp_metadata.state_dict_metadata.keys(),
            resolved_source,
            allow_full_checkpoint_overlay=config.allow_full_checkpoint_overlay,
            expected_key_filter=expected_key_filter,
            disallowed_base_keys=disallowed_base_keys,
        )
        target_state = {key: full_state[key] for key in plan["selected_keys"]}
    except (Exception, dcp.CheckpointException) as exc:
        if not coord_dist:
            raise
        preflight_error = exc
    if coord_dist:
        DistributedCheckpointer._raise_if_any_rank_failed(preflight_error, "LoRA overlay metadata preflight")

    dcp.load(
        state_dict=target_state,
        storage_reader=storage_reader,
        planner=CustomLoadPlanner(load_ema_to_reg=use_ema, allow_partial_load=False),
    )

    # Confirm the adapter checkpoint was not replaced in place between reading its completion marker
    # and finishing the DCP tensor read before applying weights or reporting verified metadata/base.
    if adapter_fp_before is not None:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        def _confirm_adapter_unchanged() -> None:
            assert_dcp_checkpoint_not_in_flight(adapter_iter_dir, credential_path=effective_credential)
            adapter_fp_after = compute_dcp_checkpoint_fingerprint(
                adapter_iter_dir, credential_path=effective_credential, model_dir=model_path
            )
            if adapter_fp_after != adapter_fp_before:
                raise RuntimeError(
                    f"LoRA overlay checkpoint {config.checkpoint_path!r} changed during load "
                    f"(before={adapter_fp_before!r}, after={adapter_fp_after!r}); refusing to report stale "
                    "completion-marker metadata as verified."
                )

        DistributedCheckpointer._run_rank0_and_broadcast(_confirm_adapter_unchanged)
    incompatible = wrapper.load_state_dict(target_state)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected keys when applying LoRA overlay: {incompatible.unexpected_keys[:10]}")

    b_norm = lora_b_l2_norm(net)
    if not math.isfinite(b_norm):
        raise RuntimeError(
            f"LoRA overlay checkpoint {config.checkpoint_path!r} ({resolved_source}) produced non-finite "
            f"lora_B L2 norm ({b_norm!r}); refusing to serve a corrupted adapter."
        )
    if not config.allow_zero_lora_b and b_norm == 0.0:
        raise RuntimeError(
            f"LoRA overlay checkpoint {config.checkpoint_path!r} ({resolved_source}) left all lora_B weights at "
            "zero; refusing to serve an uninitialized adapter."
        )

    elapsed = round(time.time() - started, 3)
    log.info(
        f"Loaded LoRA DCP overlay from {model_path} (source={resolved_source}, "
        f"lora_keys={len(plan['lora_keys'])}, extra_keys={len(plan['extra_keys'])}, "
        f"lora_b_l2_norm={b_norm:.6f}, metadata_verified={metadata_verified}, "
        f"base_verified={base_verified}, time={elapsed:.2f}s)"
    )
    return LoRAOverlaySummary(
        checkpoint_path=config.checkpoint_path.rstrip("/"),
        model_path=model_path,
        weights_source_requested=config.weights_source,
        weights_source=resolved_source,
        lora_keys_loaded=len(plan["lora_keys"]),
        extra_keys_loaded=len(plan["extra_keys"]),
        lora_module_count=module_count,
        lora_b_l2_norm=round(b_norm, 6),
        metadata_verified=metadata_verified,
        load_seconds=elapsed,
        base_verified=base_verified,
    )
