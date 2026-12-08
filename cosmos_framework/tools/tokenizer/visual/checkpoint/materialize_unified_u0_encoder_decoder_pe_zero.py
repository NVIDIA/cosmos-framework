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

"""Derive the promoted Unified U0 with trainable, zero-initialized encoder and decoder APE."""

from __future__ import annotations  # noqa: I001

import argparse
import importlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.tools.tokenizer.visual.checkpoint.materialize_unified_u0 import (
    _require_clean_repository_provenance,
    _required_module_value,
)
from cosmos_framework.checkpoint.uniae.u0_checkpoint import (
    materialize_derived_u0_checkpoint,
    validate_completed_u0_package,
    validate_oci_container_identity,
)
from cosmos_framework.checkpoint.uniae.u0_pe_zeroing import zero_unified_encoder_decoder_ape_state


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    """Validate original U0, zero both learned APE tables, and publish the derived package."""
    if not isinstance(args.container_identity, str):
        raise TypeError("Derived U0 container identity must be a string.")
    validate_oci_container_identity(args.container_identity)
    module = importlib.import_module(args.experiment_module)
    source_path = Path(_required_module_value(module, "U0_ORIGINAL_CHECKPOINT_PATH", str)).resolve()
    source_sha256 = _required_module_value(module, "U0_ORIGINAL_CHECKPOINT_SHA256", str)
    source_metadata = _required_module_value(module, "U0_ORIGINAL_REQUIRED_METADATA", dict)
    output_path = Path(args.output).resolve()
    source_manifest = validate_completed_u0_package(
        source_path,
        expected_checkpoint_sha256=source_sha256,
        expected_metadata=source_metadata,
    )
    source_git_commit = _require_clean_repository_provenance()
    source_payload = torch.load(source_path, map_location="cpu", weights_only=True)
    if not isinstance(source_payload, Mapping) or not isinstance(source_payload.get("model"), Mapping):
        raise RuntimeError("Original Unified U0 payload lacks a model-state mapping.")
    transformed_state, transform_report = zero_unified_encoder_decoder_ape_state(source_payload["model"])
    transformed_tensor_keys = (
        transform_report.encoder_regular_key,
        transform_report.encoder_ema_key,
        transform_report.decoder_regular_key,
        transform_report.decoder_ema_key,
    )
    return materialize_derived_u0_checkpoint(
        source_path,
        source_manifest,
        source_payload,
        transformed_state,
        output_path=output_path,
        transformed_tensor_keys=transformed_tensor_keys,
        transform_name="encoder_decoder_learned_pe_zero_initialization",
        transform_parameters=asdict(transform_report),
        derivation_source_git_commit=source_git_commit,
        derivation_container_identity=args.container_identity,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the fail-closed production APE-zero materializer CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-module", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--container-identity",
        default=os.environ.get("TOKENIZER_CONTAINER_IDENTITY"),
        required=os.environ.get("TOKENIZER_CONTAINER_IDENTITY") is None,
        help="Immutable container image or digest used to derive the checkpoint.",
    )
    return parser


def main() -> None:
    """Run the deterministic encoder-and-decoder APE-zero derivation."""
    manifest = materialize(_build_parser().parse_args())
    print(
        json.dumps(
            {
                "checkpoint_path": manifest["checkpoint_path"],
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "derivation": manifest["metadata"]["derivation"],
                "model_state_sha256": manifest["metadata"]["model_state_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
