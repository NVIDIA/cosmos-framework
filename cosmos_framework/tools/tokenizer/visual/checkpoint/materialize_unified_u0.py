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

"""Materialize the complete Unified U0 checkpoint from its exact S1 source."""

from __future__ import annotations  # noqa: I001

import argparse
import importlib
import json
import os
import random
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

from cosmos_framework.configs.core import instantiate
from cosmos_framework.checkpoint.uniae.checkpoint_io import load_torch_checkpoint
from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import setup_hf_cache
from cosmos_framework.checkpoint.uniae.u0_checkpoint import (
    U0WarmStartContract,
    extract_regular_source_state,
    manifest_path_for_checkpoint,
    materialize_u0_checkpoint,
    sha256_file,
    validate_oci_container_identity,
)
from cosmos_framework.runtime.io.tokenizer.uniae_paths import _TOKENIZER_REPO_ROOT, resolve_repo_root


def _required_module_value(module: ModuleType, name: str, expected_type: type[Any]) -> Any:
    """Return one required experiment constant with a useful error."""
    if not hasattr(module, name):
        raise AttributeError(f"Experiment module {module.__name__!r} lacks required U0 constant {name!r}.")
    value = getattr(module, name)
    if not isinstance(value, expected_type):
        raise TypeError(
            f"Experiment constant {name!r} must have type {expected_type.__name__}, got {type(value).__name__}."
        )
    return value


def _git_output(*args: str) -> str:
    """Run a read-only Git query from the repository root."""
    return subprocess.check_output(
        ["git", *args],
        cwd=resolve_repo_root(),
        text=True,
    ).strip()


def _require_clean_repository_provenance() -> str:
    """Return HEAD while rejecting tracked repo drift or untracked tokenizer code."""
    tracked_status = _git_output("status", "--porcelain", "--untracked-files=no")
    if tracked_status:
        raise RuntimeError(
            "U0 materialization requires no repository-wide tracked modifications because imported dependencies "
            f"affect initialization. Commit or archive these changes first:\n{tracked_status}"
        )
    canonical_package_root = Path(__file__).resolve().parents[4].relative_to(_TOKENIZER_REPO_ROOT)
    tokenizer_status = _git_output(
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        *(
            str(canonical_package_root / owner)
            for owner in (
                "callbacks/tokenizer/uniae",
                "checkpoint/tokenizer_uniae.py",
                "checkpoint/uniae",
                "compatibility/diffusers/uniae.py",
                "compatibility/legacy/uniae_datasets.py",
                "compatibility/legacy/uniae_models.py",
                "configs/base/experiment/tokenizer/imaginaire_config.py",
                "configs/base/experiment/tokenizer/imaginaire_config_test.py",
                "configs/base/experiment/tokenizer/visual",
                "data/tokenizer/visual",
                "evaluation/tokenizer/model_runners_test.py",
                "evaluation/tokenizer/visual",
                "generation/autoregressive/tokenizer_text.py",
                "generation/diffusion/noise.py",
                "generation/diffusion/noise_test.py",
                "inference/optimization/tokenizer/dense_runtime.py",
                "inference/optimization/tokenizer/dense_runtime_test.py",
                "inference/pipelines/tokenizer/__init__.py",
                "inference/pipelines/tokenizer/text.py",
                "inference/pipelines/tokenizer/visual.py",
                "inference/pipelines/tokenizer/visual_test.py",
                "inference/pipelines/tokenizer/visual_text_test.py",
                "model/tokenizer/visual/dc_ae/dc_ae_v_test.py",
                "model/tokenizer/visual/uniae",
                "parallelism/strategies/activation_checkpointing.py",
                "runtime/backends/precision.py",
                "runtime/io/tokenizer/uniae_media.py",
                "runtime/io/tokenizer/uniae_paths.py",
                "runtime/io/tokenizer/uniae_paths_offline_test.py",
                "runtime/io/tokenizer/uniae_paths_test.py",
                "runtime/io/tokenizer_hf.py",
                "runtime/io/tokenizer_hf_test.py",
                "runtime/launch/tokenizer_defaults.py",
                "runtime/launch/tokenizer_defaults_test.py",
                "runtime/manifests/tokenizer_uniae.py",
                "runtime/manifests/tokenizer_uniae_rms_norm_test.py",
                "runtime/manifests/tokenizer_uniae_text.py",
                "runtime/manifests/tokenizer_uniae_text_checkpoint_scope_gpu_test.py",
                "runtime/manifests/tokenizer_uniae_text_test.py",
                "runtime/manifests/tokenizer_visual_inference.py",
                "scripts/training/tokenizer/visual",
                "tools/tokenizer/visual",
                "trainer/optimization/ema.py",
                "trainer/optimization/tokenizer/uniae.py",
                "trainer/optimization/tokenizer/uniae_batched_muon_with_aux_adamw.py",
                "trainer/optimization/tokenizer/uniae_batched_muon_with_aux_adamw_test.py",
                "trainer/optimization/tokenizer/uniae_dion2_with_aux_adamw.py",
                "trainer/optimization/tokenizer/uniae_dion2_with_aux_adamw_test.py",
                "trainer/optimization/tokenizer/uniae_ema_test.py",
                "trainer/optimization/tokenizer/uniae_test.py",
                "trainer/pipelines/tokenizer/visual",
            )
        ),
    )
    if tokenizer_status:
        raise RuntimeError(
            "U0 materialization requires a committed canonical UniAE implementation. "
            f"Commit or archive these untracked files first:\n{tokenizer_status}"
        )
    return _git_output("rev-parse", "HEAD")


def _seed_initialization(seed: int) -> None:
    """Seed every process RNG before constructing newly initialized modules."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_text_decoder_revision(model: Any, expected_revision: str) -> None:
    """Require the instantiated text decoder to use the frozen HF revision."""
    network = getattr(model, "network", None)
    wrapper = getattr(network, "text_decoder_wrapper", None)
    if wrapper is None:
        raise RuntimeError("Unified U0 model did not instantiate its text decoder wrapper.")
    actual_revision = getattr(wrapper, "_model_revision", None)
    if actual_revision != expected_revision:
        raise RuntimeError(
            f"Unified text decoder revision mismatch: expected {expected_revision!r}, got {actual_revision!r}."
        )


def _build_contract(module: ModuleType) -> U0WarmStartContract:
    """Build the fail-closed partial-bootstrap contract declared by the recipe."""
    allowed_prefixes = _required_module_value(module, "U0_ALLOWED_FRESH_MODEL_KEY_PREFIXES", tuple)
    required_prefixes = _required_module_value(module, "U0_REQUIRED_LOADED_MODEL_KEY_PREFIXES", tuple)
    if any(not isinstance(prefix, str) for prefix in (*allowed_prefixes, *required_prefixes)):
        raise TypeError("U0 model-key prefix declarations must contain only strings.")
    return U0WarmStartContract(
        source_model_state_key=_required_module_value(module, "S1_BOOTSTRAP_MODEL_STATE_KEY", str),
        source_model_namespace=_required_module_value(module, "S1_BOOTSTRAP_MODEL_NAMESPACE", str),
        allowed_fresh_model_key_prefixes=allowed_prefixes,
        required_loaded_model_key_prefixes=required_prefixes,
    )


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    """Materialize and verify the configured U0 artifact."""
    if not isinstance(args.container_identity, str):
        raise TypeError(f"U0 container identity must be a string, got {type(args.container_identity).__name__}.")
    validate_oci_container_identity(args.container_identity)
    setup_hf_cache()
    module = importlib.import_module(args.experiment_module)
    source_path = Path(_required_module_value(module, "S1_BOOTSTRAP_CHECKPOINT_PATH", str)).resolve()
    output_path = Path(args.output or _required_module_value(module, "U0_ORIGINAL_CHECKPOINT_PATH", str)).resolve()
    expected_source_sha256 = _required_module_value(module, "S1_BOOTSTRAP_CHECKPOINT_SHA256", str)
    initialization_seed = _required_module_value(module, "U0_INITIALIZATION_SEED", int)
    text_decoder_revision = _required_module_value(module, "NEMOTRON_2B_SNAPSHOT_REVISION", str)
    contract = _build_contract(module)

    if not source_path.is_file():
        raise FileNotFoundError(f"U0 S1 source checkpoint does not exist: {source_path}")
    actual_source_sha256 = sha256_file(source_path)
    if actual_source_sha256 != expected_source_sha256:
        raise RuntimeError(
            f"U0 S1 source SHA-256 mismatch: expected {expected_source_sha256}, got {actual_source_sha256}."
        )
    if output_path.exists() or manifest_path_for_checkpoint(output_path).exists():
        raise FileExistsError(f"Refusing to replace an existing U0 artifact package at {output_path}.")

    source_git_commit = _require_clean_repository_provenance()
    _seed_initialization(initialization_seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Unified U0 materialization requested CUDA, but CUDA is unavailable.")
    model = instantiate(module.model)
    model = model.to(args.device, memory_format=torch.preserve_format)
    model.on_train_start(torch.preserve_format)
    _validate_text_decoder_revision(model, text_decoder_revision)

    source_checkpoint = load_torch_checkpoint(
        str(source_path),
        map_location=lambda storage, _location: storage,
    )
    if not isinstance(source_checkpoint, dict):
        raise TypeError(f"U0 S1 source checkpoint must be a dictionary, got {type(source_checkpoint).__name__}.")
    source_regular_state, ignored_source_ema_keys = extract_regular_source_state(source_checkpoint, contract)
    manifest = materialize_u0_checkpoint(
        model,
        source_regular_state,
        output_path=output_path,
        contract=contract,
        source_checkpoint_path=str(source_path),
        source_checkpoint_sha256=actual_source_sha256,
        initialization_seed=initialization_seed,
        experiment_module=args.experiment_module,
        text_decoder_snapshot_revision=text_decoder_revision,
        source_git_commit=source_git_commit,
        container_identity=args.container_identity,
        ignored_source_ema_keys=ignored_source_ema_keys,
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-module", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--container-identity",
        default=os.environ.get("TOKENIZER_CONTAINER_IDENTITY"),
        required=os.environ.get("TOKENIZER_CONTAINER_IDENTITY") is None,
        help="Immutable container image or digest used to construct U0.",
    )
    return parser


def main() -> None:
    """Run Unified U0 materialization."""
    manifest = materialize(_build_parser().parse_args())
    print(
        json.dumps(
            {
                "checkpoint_path": manifest["checkpoint_path"],
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "ema_parameter_count": manifest["ema_parameter_count"],
                "model_state_sha256": manifest["metadata"]["model_state_sha256"],
                "tensor_count": len(manifest["tensor_hashes"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
