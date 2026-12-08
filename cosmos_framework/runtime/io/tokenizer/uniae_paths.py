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

"""Path helpers for tokenizer-local caches, logs, and repo-relative roots."""

from __future__ import annotations

import getpass
import os
from pathlib import Path

from loguru import logger

from cosmos_framework.runtime.launch.defaults import get_shared_hf_cache

_LEGACY_NFS_ROOT = Path("/nfs/dir")
_TOKENIZER_REPO_ROOT = Path(__file__).resolve().parents[4]
_LEGACY_ROOTS = (_LEGACY_NFS_ROOT,)

# Team-shared HuggingFace cache on GCP Lustre. Default target for tokenizer HF
# downloads so the team shares one cache instead of duplicating per-user copies.
# World-writable via umask 000 in the GCP submit/launch commands.
SHARED_HF_CACHE = Path(get_shared_hf_cache())


def _normalized_path(path: Path) -> Path:
    """Return an absolute, normalized path without resolving mountpoints."""
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _is_relative_to(path: Path, prefix: Path) -> bool:
    """Return whether ``path`` is nested under ``prefix``."""
    try:
        _normalized_path(path).relative_to(_normalized_path(prefix))
    except ValueError:
        return False
    return True


def _is_legacy_path(path: Path) -> bool:
    """Return whether ``path`` points at a deprecated DIR mount root."""
    return any(_is_relative_to(path, legacy_root) for legacy_root in _LEGACY_ROOTS)


def _get_nonlegacy_env_path(*names: str) -> Path | None:
    """Return the first configured path that does not point at a legacy mount."""
    for name in names:
        configured_path = os.environ.get(name)
        if not configured_path:
            continue
        path = Path(configured_path).expanduser()
        if not _is_legacy_path(path):
            return path.resolve()
        logger.info("Ignoring legacy tokenizer path override {}={}", name, configured_path)
    return None


def _should_override_legacy_env_path(existing_path: str, desired_path: Path) -> bool:
    """Replace stale legacy cache env vars when tokenizer code is running from Lustre."""
    current_path = Path(existing_path).expanduser()
    return _is_legacy_path(current_path) and not _is_legacy_path(desired_path)


def resolve_repo_root() -> Path:
    """Return the tokenizer repo root, allowing env overrides for launcher flows."""
    configured_root = _get_nonlegacy_env_path("TOKENIZER_REPO_ROOT", "IMAGINAIRE_ROOT")
    if configured_root:
        return configured_root
    return _TOKENIZER_REPO_ROOT


def resolve_username(user: str | None = None) -> str:
    """Return the effective tokenizer username."""
    if user:
        return user
    env_user = os.environ.get("TOKENIZER_HF_CACHE_USER") or os.environ.get("USER")
    if env_user and env_user != "root":
        return env_user
    return getpass.getuser()


def resolve_user_root(user: str | None = None) -> Path:
    """Return the per-user tokenizer root that owns repo/cache/output directories."""
    configured_root = _get_nonlegacy_env_path("TOKENIZER_USER_ROOT", "IMAGINAIRE_USER_ROOT")
    if configured_root:
        return configured_root

    resolved_user = resolve_username(user)
    repo_user_root = resolve_repo_root().parent
    if repo_user_root.name == resolved_user:
        return repo_user_root

    default_user_root = Path.home() / ".cache" / "cosmos_framework" / "tokenizer" / resolved_user
    logger.warning(
        "No Lustre tokenizer user root exists for {}; using {}. "
        "Move legacy /nfs/dir or /path/to/dir content into the cosmos portfolio if needed.",
        resolved_user,
        default_user_root,
    )
    return default_user_root


def resolve_cache_root(user: str | None = None) -> Path:
    """Return the tokenizer cache root."""
    configured_root = _get_nonlegacy_env_path("IMAGINAIRE_CACHE_DIR")
    if configured_root:
        return configured_root
    return (resolve_user_root(user) / "cosmos-framework-cache").resolve()


def resolve_output_root(user: str | None = None) -> Path:
    """Return the tokenizer output root."""
    configured_root = _get_nonlegacy_env_path("IMAGINAIRE_OUTPUT_ROOT")
    if configured_root:
        return configured_root
    return (resolve_user_root(user) / "cosmos-framework-output").resolve()


def resolve_log_root(user: str | None = None) -> Path:
    """Return the tokenizer log root."""
    configured_root = _get_nonlegacy_env_path("TOKENIZER_LOG_ROOT")
    if configured_root:
        return configured_root
    return (resolve_user_root(user) / "logs" / "cosmos3_tokenizer").resolve()


def resolve_checkpoint_cache_root(user: str | None = None) -> Path:
    """Return the local checkpoint cache root for downloaded tokenizer checkpoints."""


    return resolve_cache_root(user) / "tokenizer_checkpoints"


def resolve_python_extra_root(user: str | None = None) -> Path:
    """Return the tokenizer extra runtime dependency cache root."""
    return resolve_cache_root(user) / "python-extra"


def resolve_tokenbench_cache_root(user: str | None = None) -> Path:
    """Return the local TokenBench cache root."""
    return resolve_cache_root(user) / "tokenbench_daily_eval_v2"


def resolve_hf_cache_dir(user: str | None = None) -> Path:
    """Return the tokenizer HuggingFace cache directory.

    Defaults to the team-shared cache (``SHARED_HF_CACHE``) so HuggingFace
    downloads are reused across users instead of duplicated per user. Set
    ``TOKENIZER_HF_CACHE_DIR`` or ``TOKENIZER_HF_CACHE_ROOT`` to override.

    ``HF_HOME`` is intentionally not treated as an input override. Tokenizer
    jobs own their HuggingFace cache location through tokenizer-specific envs,
    then publish the resolved path back to ``HF_HOME`` for libraries that read
    the standard HuggingFace variables.
    """
    configured_cache_dir = _get_nonlegacy_env_path("TOKENIZER_HF_CACHE_DIR")
    if configured_cache_dir:
        return configured_cache_dir

    configured_root = os.environ.get("TOKENIZER_HF_CACHE_ROOT")
    if configured_root:
        configured_path = Path(configured_root).expanduser()
        # Legacy roots are ignored; fall through to the team-shared default.
        if _is_legacy_path(configured_path):
            return SHARED_HF_CACHE
        # The root is already an explicit HF cache dir (named "huggingface" or
        # containing a "hub/" subdir), so use it verbatim. Point this at the
        # shared cache to share via TOKENIZER_HF_CACHE_ROOT.
        if configured_path.name == "huggingface" or (configured_path / "hub").exists():
            return configured_path.resolve()
        # Otherwise the root is a users-root container: lay out a deliberately
        # per-user cache under it ({root}/{user}/the internal repository-cache/huggingface).
        # This is an explicit opt-out of the shared default, so it stays per-user.
        return (configured_path / resolve_username(user) / "cosmos-framework-cache" / "huggingface").resolve()

    return SHARED_HF_CACHE


def resolve_torch_home(user: str | None = None) -> Path:
    """Return the tokenizer torch hub root."""
    desired_torch_home = resolve_cache_root(user)
    configured_torch_home = os.environ.get("TORCH_HOME")
    if configured_torch_home:
        if not _should_override_legacy_env_path(configured_torch_home, desired_torch_home):
            return Path(configured_torch_home).expanduser().resolve()
    return desired_torch_home


def configure_hf_cache_env(user: str | None = None, force: bool = False) -> Path:
    """Populate tokenizer cache-related env vars with Lustre-aware defaults."""
    desired_hf_home = resolve_hf_cache_dir(user)
    desired_hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZER_HF_CACHE_DIR"] = str(desired_hf_home)
    os.environ["HF_HOME"] = str(desired_hf_home)

    resolved_hf_home = desired_hf_home

    desired_hf_hub_cache = resolved_hf_home / "hub"
    desired_hf_hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(desired_hf_hub_cache)

    desired_transformers_cache = resolved_hf_home / "transformers"
    desired_transformers_cache.mkdir(parents=True, exist_ok=True)
    os.environ["TRANSFORMERS_CACHE"] = str(desired_transformers_cache)

    desired_torch_home = resolve_torch_home(user)
    existing_torch_home = os.environ.get("TORCH_HOME")
    if (
        force
        or existing_torch_home is None
        or _should_override_legacy_env_path(existing_torch_home, desired_torch_home)
    ):
        desired_torch_home.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(desired_torch_home)

    return resolved_hf_home
