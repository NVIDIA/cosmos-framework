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

"""Configuration helpers shared by model export scripts."""

import importlib
import inspect
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config




def load_json_object(path: Path) -> dict[str, Any]:
    """Read an export JSON sidecar that must contain an object."""
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def resolve_generator_kv_heads(num_key_value_heads: int, gen_num_key_value_heads: int | None, *, is_moe: bool) -> int:
    """Preserve GQA defaults and restrict generator-specific KV heads to MoE exports."""
    resolved = num_key_value_heads if gen_num_key_value_heads is None else gen_num_key_value_heads
    if resolved != num_key_value_heads and not is_moe:
        raise ValueError("Generator-specific KV heads are unsupported for dense Diffusers export.")
    return resolved


def resolve_reasoner_cache_path(uri: str, cache_dir: Path | None = None) -> Path:
    """Map a configured S3 reasoner URI to its collision-free local cache path."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Configured reasoner checkpoint must be an S3 URI, got {uri!r}.")
    if cache_dir is None:
        cache_dir = Path("/tmp") / (os.environ.get("USER") or "root") / "s3"
    return cache_dir / uri.removeprefix("s3://").rstrip("/")


def _discover_experiment_module(config_module_name: str, config_module_file: str, experiment: str) -> str | None:
    """Find a selector without importing catalogs, preferring production registrations."""
    config_dir = Path(config_module_file).resolve().parent
    config_package = config_module_name.rsplit(".", 1)[0]
    escaped_experiment = re.escape(experiment)
    declaration = re.compile(
        rf"(?:^{escaped_experiment}\s*(?::[^=\n]+)?=|[\"']{escaped_experiment}[\"'])",
        re.MULTILINE,
    )
    for directory in ("production", "experiment"):
        registry_dir = config_dir / directory
        matches = [
            path
            for path in sorted(registry_dir.rglob("*.py"))
            if path.name != "__init__.py"
            and not path.name.startswith("test_")
            and not path.name.endswith("_test.py")
            and not {"test", "tests"}.intersection(path.relative_to(registry_dir).parts[:-1])
            and declaration.search(path.read_text())
        ]
        if len(matches) == 1:
            relative_module = matches[0].relative_to(config_dir).with_suffix("")
            experiment_module = ".".join((config_package, *relative_module.parts))
            log.info(f"Discovered experiment module {experiment_module} for {experiment}")
            return experiment_module
        if len(matches) > 1:
            log.warning(
                f"Found {len(matches)} {directory} modules defining {experiment!r}; "
                "falling back to full experiment loading"
            )
            return None
    return None


def load_config_with_experiment_discovery(
    config_file: str,
    experiment: str,
    *,
    overrides: list[str] = [],
) -> "Config":
    """Load a production selector or a unique research experiment without unrelated catalogs.

    Production registrations take precedence over the research experiment tree.
    Configs that define experiments dynamically, or produce an ambiguous match within a tree,
    retain the established full-package registration behavior.
    """
    assert TRAINING
    from cosmos_framework.configs.base import config as config_helper

    config_module_name = config_helper.get_config_module(config_file)
    config_module = importlib.import_module(config_module_name)
    make_config = config_module.make_config
    make_config_parameters = inspect.signature(make_config).parameters
    config_module_file = getattr(config_module, "__file__", None)
    experiment_module: str | None = None

    if "experiment_module" in make_config_parameters and config_module_file is not None:
        experiment_module = _discover_experiment_module(config_module_name, config_module_file, experiment)

    config = make_config(experiment_module=experiment_module) if experiment_module is not None else make_config()
    return config_helper.override(config, ["--", f"experiment={experiment}", *overrides])
