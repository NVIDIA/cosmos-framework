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

"""Export an inference document from a legacy MODULE config or a full configuration document.

Composition runs on the framework's own config store (``COSMOS_TRAINING=1``, a training
environment), so inference in the public-checkpoint mode can read the exported document
instead of composing the training config store itself. For example::

    python /path/to/legacy_inference_config.py \
        --legacy-root /path/to/the internal repository \
        --config-file projects/cosmos3/cosmos3/configs/base/config.py \
        --experiment my_experiment --override=model.config.precision=bfloat16 \
        --output inference.json

Composition, constructor defaults, and validation during structuring belong to
the config implementation. Export preserves the resolved values, including
resource paths. This tool does not instantiate models, initialize distributed
execution, or load checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _select_checkout(legacy_root: Path | None) -> None:
    """Put a checkout root first on ``sys.path`` so its relative MODULE config paths import."""
    if legacy_root is None:
        return
    root = legacy_root.expanduser().resolve()
    # The framework package's place in this checkout (the release rewrites the path for the public layout).
    package = root / "cosmos_framework"
    if not (package / "inference/config/loader.py").is_file():
        raise ValueError(f"Not a checkout holding the framework package: {root} (expected {package})")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def export_legacy_config(
    config_file: str,
    experiment: str = "",
    overrides: list[str] | None = None,
    *,
    legacy_root: Path | None = None,
) -> dict[str, Any]:
    """Resolve a legacy MODULE or full document into a versioned inference view.

    The composition is the inference loader's own (``compose_legacy_inference_document``); this
    tool only selects the checkout and normalizes the bracketed override form the original CLI
    accepted. Model-only HF documents can be read directly by the inference consumer.
    """
    _select_checkout(legacy_root)

    # These imports must remain inside conversion. Importing the export tool or
    # displaying its CLI help must not import the training environment.
    from cosmos_framework.inference.config.loader import compose_legacy_inference_document
    from cosmos_framework.inference.preprocessing.requests import _normalize_dotlist_overrides

    return compose_legacy_inference_document(
        config_file, experiment, _normalize_dotlist_overrides(list(overrides or ()))
    )


def main(argv: list[str] | None = None) -> None:
    """Write a portable inference document preserving exact effective values."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config-file", required=True, help="MODULE .py path (relative to the checkout) or full JSON/YAML config"
    )
    parser.add_argument("--experiment", default="", help="Hydra experiment name")
    parser.add_argument("--override", action="append", default=[], help="Repeat for each dotlist override")
    parser.add_argument("--output", type=Path, required=True, help="Destination .json, .yaml or .yml document")
    parser.add_argument(
        "--legacy-root", type=Path, help="cosmos-framework checkout whose relative MODULE config paths to import"
    )
    args = parser.parse_args(argv)
    if args.output.suffix.lower() not in (".json", ".yaml", ".yml"):
        parser.error("--output must have a .json, .yaml or .yml extension")

    # The export venue composes the training config store on CPU, as the former
    # original-environment subprocess did; an explicit environment still wins.
    os.environ.setdefault("COSMOS_TRAINING", "1")
    os.environ.setdefault("COSMOS_DEVICE", "cpu")
    document = export_legacy_config(args.config_file, args.experiment, args.override, legacy_root=args.legacy_root)

    if args.output.suffix.lower() == ".json":
        contents = json.dumps(document, indent=2, sort_keys=True)
    else:
        import yaml

        contents = yaml.safe_dump(document, sort_keys=True)
    # This is configuration transport, not publication. Release string
    # replacements would alter checkpoint/resource paths and execution values.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
