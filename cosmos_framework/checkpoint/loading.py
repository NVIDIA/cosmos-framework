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

"""Database of released checkpoints.

The database maps checkpoint internal URIs to public URIs and associates metadata (e.g.
experiment name).

## Usage

Register a checkpoint:

```python
CheckpointConfig(
    uuid="0e8177cc-0db5-4cfd-a8a4-b820c772f4fc",
    s3=CheckpointDirS3(
        uri="s3://bucket/path/to/checkpoint",
    ),
    hf=CheckpointDirHf(
        repository="org/repo",
        revision="revision",
        subdirectory="path/to/checkpoint",
    ),
).register()
```

Checkpoints can be referenced by UUID, S3 URI, or local path. Optionally, use `get_checkpoint_uri` to validate and normalize the URI.

```python
# S3 URI
checkpoint_uri = get_checkpoint_uri("s3://bucket/path/to/checkpoint")
# UUID
checkpoint_uri = get_checkpoint_uri("0e8177cc-0db5-4cfd-a8a4-b820c772f4fc")
# Local path
checkpoint_uri = get_checkpoint_uri("/path/to/checkpoint", check_exists=True)
```

When the checkpoint is loaded, call 'download_checkpoint':

```python
from cosmos_framework.configs.core.flags import INTERNAL

if not INTERNAL:
    from cosmos_framework.checkpoint.loading import download_checkpoint

    checkpoint_uri = download_checkpoint(checkpoint_uri)

load_checkpoint(checkpoint_uri)
```
"""

import collections.abc
import functools
import json
import os
import os.path as osp
import pathlib
import re
import shlex
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from enum import IntEnum
from pathlib import Path
from typing import Annotated, Any, Callable, TypeAlias

import pydantic
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from typing_extensions import Self, override

from cosmos_framework.checkpoint.dcp import CustomLoadPlanner, CustomSavePlanner, ModelWrapper
from cosmos_framework.checkpoint.storage.s3_filesystem import S3StorageReader
from cosmos_framework.configs.core.flags import EXPERIMENTAL_CHECKPOINTS, INTERNAL, StrEnum
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.transforms.freeze import _QWEN_VL_TYPES

try:
    from filelock import SoftReadWriteLock
except ImportError:  # Older filelock versions in some inference containers.
    try:
        from filelock import ReadWriteLock as SoftReadWriteLock
    except ImportError:
        from filelock import FileLock

        class SoftReadWriteLock:
            """Compatibility adapter for filelock versions without read/write locks."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._lock = FileLock(*args, **kwargs)

            def write_lock(self) -> FileLock:
                return self._lock


_HF_CLI_PROJECT = Path(__file__).resolve().with_name("hf_cli")


def _is_uuid(checkpoint_uri: str) -> bool:
    """Return True if the URI is a UUID."""
    try:
        uuid.UUID(str(checkpoint_uri))
        return True
    except ValueError:
        return False


def _is_path(checkpoint_uri: str) -> bool:
    """Return True if the URI is a local path."""
    return not ("://" in checkpoint_uri or _is_uuid(checkpoint_uri))


def normalize_uri(checkpoint_uri: str) -> str:
    """Normalize checkpoint URI."""
    checkpoint_uri = checkpoint_uri.rstrip("/")
    if checkpoint_uri.startswith("s3://"):
        checkpoint_uri = checkpoint_uri.removesuffix("/model")
    return checkpoint_uri


def sanitize_uri(checkpoint_uri: str) -> str:
    """Sanitize checkpoint URI."""
    checkpoint_uri = normalize_uri(checkpoint_uri)
    if checkpoint_uri.startswith("s3://"):
        checkpoint_uri = checkpoint_uri.removeprefix("s3://").split("/", 1)[1]
        checkpoint_uri = f"s3://bucket/{checkpoint_uri}"
    return checkpoint_uri


class _CheckpointUri(pydantic.BaseModel):
    """Config for checkpoint file/directory."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    metadata: dict = pydantic.Field(default_factory=dict)
    """File metadata.

    Only used for debugging.
    """


def _validate_s3_uri(uri: str) -> str:
    """Validate and normalize S3 URI."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}. Must start with 's3://'")
    return normalize_uri(uri)


S3Uri = Annotated[str, pydantic.AfterValidator(_validate_s3_uri)]


class _CheckpointS3(_CheckpointUri):
    """Config for checkpoint on S3."""

    uri: S3Uri
    """S3 URI."""


class CheckpointFileS3(_CheckpointS3):
    """Config for checkpoint file on S3."""


class CheckpointDirS3(_CheckpointS3):
    """Config for checkpoint directory on S3."""


CheckpointS3: TypeAlias = CheckpointFileS3 | CheckpointDirS3


def _hf_download(cmd_args: list[str]) -> str:
    """Run Hugging Face CLI download command and return the local path.

    Uses a separately locked Hugging Face CLI because the dependency in the
    application environment is too old and not robust. By default, each call
    uses an isolated environment so this also works from read-only installs.
    Callers that make repeated downloads can set
    ``IMAGINAIRE_HF_CLI_ENVIRONMENT`` to reuse a dedicated environment.
    """
    is_rank0 = os.environ.get("RANK", "0") == "0"
    hf_cli_environment = os.environ.get("IMAGINAIRE_HF_CLI_ENVIRONMENT")
    cmd = [
        "uv",
        "run",
    ]
    if hf_cli_environment is None:
        cmd.append("--isolated")
    cmd.extend(
        [
            "--project",
            str(_HF_CLI_PROJECT),
            "--locked",
            "--no-default-groups",
            "hf",
            "download",
            "--format=json",
            *cmd_args,
        ]
    )
    log.info(f"{shlex.join(cmd)}")
    env = None
    if hf_cli_environment is not None:
        env = os.environ | {"UV_PROJECT_ENVIRONMENT": hf_cli_environment}
    output = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=None if is_rank0 else subprocess.PIPE,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(output.stdout)["path"]


class RepositoryType(StrEnum):
    """Repository type."""

    MODEL = "model"
    """Model repository."""
    DATASET = "dataset"
    """Dataset repository."""


class _CheckpointHf(_CheckpointUri, ABC):
    """Config for checkpoint on Hugging Face."""

    repository: str
    """Repository id (organization/repository)."""
    repository_type: RepositoryType = RepositoryType.MODEL
    """Repository type."""
    revision: str
    """Git revision id which can be a branch name, a tag, or a commit hash."""

    _path: str | None = None
    """Local path."""

    @abstractmethod
    def _download(self) -> str: ...

    def download(self) -> str:
        """Download checkpoint and return the local path."""
        if self._path is None:
            self._path = self._download()
        return self._path


class CheckpointFileHf(_CheckpointHf):
    """Config for checkpoint file on Hugging Face."""

    filename: str
    """File name."""

    @override
    def _download(self) -> str:
        """Download checkpoint and return the local path."""
        from importlib.util import find_spec
        if find_spec("cosmos_framework.utils.checkpoint_db") is not None:
            from cosmos_framework.utils.checkpoint_db import CheckpointFileHf as PublicCheckpoint
            return PublicCheckpoint(**self.model_dump()).download()
        cmd_args = [
            self.repository,
            "--repo-type",
            self.repository_type.value,
            "--revision",
            self.revision,
            self.filename,
        ]
        path = _hf_download(cmd_args)
        assert os.path.exists(path), path
        return path


class CheckpointDirHf(_CheckpointHf):
    """Config for checkpoint directory on Hugging Face."""

    subdirectory: str = ""
    """Repository subdirectory."""

    @property
    def uri(self) -> str:
        """The ``hf://<repository>[/<subdirectory>]`` spelling of this directory."""
        return f"hf://{self.repository}" + (f"/{self.subdirectory}" if self.subdirectory else "")

    include: tuple[str, ...] = ()
    """Include patterns.

    See https://huggingface.co/docs/huggingface_hub/en/guides/download#filter-files-to-download
    """
    exclude: tuple[str, ...] = ()
    """Exclude patterns.

    See https://huggingface.co/docs/huggingface_hub/en/guides/download#filter-files-to-download
    """

    @override
    def _download(self) -> str:
        """Download checkpoint and return the local path."""
        from importlib.util import find_spec
        if find_spec("cosmos_framework.utils.checkpoint_db") is not None:
            from cosmos_framework.utils.checkpoint_db import CheckpointDirHf as PublicCheckpoint
            return PublicCheckpoint(**self.model_dump()).download()
        include = list(self.include) or ["*"]
        exclude = list(self.exclude)
        if self.subdirectory:
            for patterns in [include, exclude]:
                for i, pattern in enumerate(patterns):
                    patterns[i] = os.path.join(self.subdirectory, pattern)

        cmd_args = [
            self.repository,
            "--repo-type",
            self.repository_type.value,
            "--revision",
            self.revision,
        ]
        for pattern in include:
            cmd_args.extend(["--include", pattern])
        for pattern in exclude:
            cmd_args.extend(["--exclude", pattern])
        path = _hf_download(cmd_args)
        if self.subdirectory:
            path = os.path.join(path, self.subdirectory)
        assert os.path.exists(path), path
        return path


CheckpointHf: TypeAlias = CheckpointFileHf | CheckpointDirHf


class CheckpointConfig(pydantic.BaseModel):
    """Config for checkpoint."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    uuid: str
    """Checkpoint UUID."""
    name: str
    """Checkpoint name.

    Only used for debugging.
    """
    metadata: dict = pydantic.Field(default_factory=dict)
    """Checkpoint metadata.

    Only used for debugging.
    """
    experiment: str | None = None
    """Hydra experiment name."""
    config_file: str | None = None
    """Hydra config file."""

    s3: CheckpointS3
    """Config for checkpoint on S3."""
    hf: CheckpointHf
    """Config for checkpoint on Hugging Face."""
    post_download: Callable[[str], None] | None = pydantic.Field(default=None, exclude=True)
    """Optional callback invoked with the local path after a successful download.

    Used to materialize derived artifacts inside the cache directory so downstream
    loaders see the expected file layout (e.g. wrap a safetensors export back into
    a legacy ``.ckpt`` for loaders that only read ``torch.load`` checkpoints).
    Must be idempotent — invoked on every ``download()`` call.
    """

    @property
    def full_name(self) -> str:
        """Return full name for debugging."""
        return f"{self.name}({self.uuid})"

    def download(self) -> str:
        """Download checkpoint and return the local path."""
        if INTERNAL:
            return self.s3.uri

        include = getattr(self.hf, "include", ())
        if include:
            _config_patterns = {"*.json", "*.txt", "*.yaml", "*.yml", "*.md"}
            kind = "tokenizer/config files" if set(include).issubset(_config_patterns) else "files"
            log.info(f"Downloading {self.hf.repository} {kind} ({', '.join(include)})")
        else:
            log.info(f"Downloading checkpoint {self.full_name}")
        path = self.hf.download()
        if self.post_download is not None:
            self.post_download(path)
        return path

    @classmethod
    def maybe_from_uri(cls, uri: str) -> Self | None:
        """Return checkpoint config for URI if found, otherwise None.

        A registered directory checkpoint also answers to its Hugging Face spelling, ``hf://<repository>`` (plus
        ``/<subdirectory>`` when it has one): the public training configs name the reasoner backbone that way, and the
        export resolves it through the registry's pinned revision.
        """
        uri = normalize_uri(uri)
        if (checkpoint := _CHECKPOINTS.get(uri, None)) is not None:
            return checkpoint
        if uri.startswith("hf://"):
            for checkpoint in _CHECKPOINTS.values():
                if isinstance(checkpoint.hf, CheckpointDirHf) and checkpoint.hf.uri == uri:
                    return checkpoint
        return None

    @classmethod
    def from_uri(cls, uri: str) -> Self:
        """Return checkpoint config for URI if found, otherwise raise an error."""
        self = cls.maybe_from_uri(uri)
        if self is None:
            raise ValueError(
                f"Checkpoint '{uri}' not found. Set 'export COSMOS_EXPERIMENTAL_CHECKPOINTS=1' to include experimental checkpoints."
            )
        return self

    def register(self):
        """Register checkpoint config."""
        register_checkpoint(self)


_CHECKPOINTS: dict[str, CheckpointConfig] = {}
"""Mapping from checkpoint URI to checkpoint config."""


def register_checkpoint(checkpoint_config: CheckpointConfig):
    """Register checkpoint config.

    DEPRECATED: Use 'CheckpointConfig.register' instead.
    """
    for uri in [checkpoint_config.uuid, checkpoint_config.s3.uri]:
        if uri in _CHECKPOINTS:
            raise ValueError(f"Checkpoint '{uri}' already registered.")
        _CHECKPOINTS[uri] = checkpoint_config


def get_checkpoint_uri(checkpoint_uri: str, *, check_exists: bool = False) -> str:
    """Validate and normalize checkpoint URI."""
    checkpoint_uri = normalize_uri(checkpoint_uri)
    if (checkpoint := CheckpointConfig.maybe_from_uri(checkpoint_uri)) is not None:
        return checkpoint.s3.uri
    if checkpoint_uri.startswith("hf://"):
        return checkpoint_uri
    if _is_path(checkpoint_uri):
        if check_exists:
            checkpoint_path = Path(checkpoint_uri).expanduser().absolute()
            if not checkpoint_path.exists():
                raise ValueError(f"Checkpoint '{checkpoint_path}' does not exist.")
            checkpoint_uri = str(checkpoint_path)
        return checkpoint_uri
    if INTERNAL:
        return checkpoint_uri
    raise ValueError(
        f"Checkpoint '{checkpoint_uri}' not found. Set 'export COSMOS_EXPERIMENTAL_CHECKPOINTS=1' to include experimental checkpoints."
    )


@functools.lru_cache
def _download_hf_checkpoint(checkpoint_hf: str) -> str:
    # Parse hf://org/repo/path/to/file.pth
    assert checkpoint_hf.startswith("hf://"), f"Not a HuggingFace URI: {checkpoint_hf}"
    hf_path = checkpoint_hf.removeprefix("hf://")
    # Split into repo_id (org/repo) and filename (path/to/file.pth)
    parts = hf_path.split("/")
    if len(parts) < 3:
        raise ValueError(
            f"Invalid HuggingFace URI format: {checkpoint_hf}. Expected format: hf://org/repo/path/to/file.pth"
        )
    repo_id = "/".join(parts[:2])  # org/repo
    filename = "/".join(parts[2:])  # path/to/file.pth
    return CheckpointFileHf(
        repository=repo_id,
        revision="main",
        filename=filename,
    ).download()


@functools.lru_cache
def download_checkpoint(checkpoint_uri: str, *, check_exists: bool = True) -> str:
    """Download a checkpoint by URI and return the local path.

    DEPRECATED: Use 'download_checkpoint_v2' instead.

    This should only be used when the checkpoint is loaded. If you just need a
    URI, use 'get_checkpoint_uri' instead.

    Downloaded checkpoints are cached, so calling this multiple times will
    return the same path.

    Supports:
    - Checkpoint UUID: 0e8177cc-0db5-4cfd-a8a4-b820c772f4fc
    - S3 URI: s3://bucket/path/to/checkpoint
    - HuggingFace URI: hf://org/repo/path/to/file.pth
    - Local path: /path/to/checkpoint
    """
    # Local-path short-circuit: if the URI exists on disk, return it as-is
    # without consulting the registry. Prevents the registry from rewriting
    # a known basename (e.g. Wan2.2_VAE.pth) into an s3:// URI we can't open.
    if os.path.exists(checkpoint_uri):
        return checkpoint_uri
    if INTERNAL:
        return checkpoint_uri
    if (checkpoint := CheckpointConfig.maybe_from_uri(checkpoint_uri)) is not None:
        return checkpoint.download()
    if checkpoint_uri.startswith("hf://"):
        return _download_hf_checkpoint(checkpoint_uri)
    if check_exists and not os.path.exists(checkpoint_uri):
        raise ValueError(f"Checkpoint path {checkpoint_uri} does not exist.")
    return checkpoint_uri


@functools.lru_cache
def download_checkpoint_v2(checkpoint_uri: str, *, check_exists: bool = True) -> str:
    """Maybe download a checkpoint by URI and return the local path.

    Similar to 'download_checkpoint', but unknown S3 URIs are passed through.
    """
    if INTERNAL:
        return checkpoint_uri
    if (checkpoint := CheckpointConfig.maybe_from_uri(sanitize_uri(checkpoint_uri))) is not None:
        return checkpoint.download()
    if checkpoint_uri.startswith("s3://"):
        return checkpoint_uri
    if checkpoint_uri.startswith("hf://"):
        return _download_hf_checkpoint(checkpoint_uri)
    # Bare relative registry path produced by Cosmos3-Edge-Policy-DROID. Its checkpoint
    # conversion exports the Wan2.2 VAE tokenizer with an empty ``bucket_name`` (Nano
    # exports ``bucket_name="bucket"``), so ``Wan2pt2VAEInterface`` forwards the raw relative
    # ``vae_path`` ("pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth") here instead of the
    # ``s3://bucket/...`` key. Re-form that key so it resolves through the registry and
    # auto-downloads from HF, matching Nano's path. Local files still take precedence (below).
    if "://" not in checkpoint_uri and not os.path.exists(checkpoint_uri):
        registered = CheckpointConfig.maybe_from_uri(sanitize_uri(f"s3://bucket/{checkpoint_uri}"))
        if registered is not None:
            return registered.download()
    if check_exists and not os.path.exists(checkpoint_uri):
        raise ValueError(f"Checkpoint path {checkpoint_uri} does not exist.")
    return checkpoint_uri


get_checkpoint_path = download_checkpoint
"""DEPRECATED: Use 'download_checkpoint' instead."""


def _get_overlay_config(model_type: str) -> tuple[list[str], collections.abc.Callable[[str], bool]]:
    """Return ``(skip_patterns, is_lm_key)`` for the backbone.pretrained_weights overlay.

    ``skip_patterns`` are regex patterns for resolved model keys that are expected to
    be absent from the LLM overlay checkpoint (visual encoder + projector); they are
    passed as ``extra_skip_patterns`` to :meth:`HFModel.load_weights`, which merges
    them with the model-type fixed list and forwards the union as ``skip_patterns``
    to :func:`load_vlm_model` so its Phase-6 completeness check tolerates them.
    Every OTHER missing model key still raises.

    ``is_lm_key`` is a predicate that decides whether a key returned in ``keys_loaded``
    counts as a "language-model parameter" for VLMModel's post-overlay sanity check.
    Implemented as the inverse of ``skip_patterns`` — a loaded key counts as an LM key
    iff it does NOT match any of the visual/projector skip regexes. This mirrors
    exactly what ``load_vlm_model``'s Phase-5 skip logic does, so the two checks can
    never disagree under HF state-dict layout variations (e.g. ``model.model.*``
    vs. ``model.language_model.*``).

    Family-specific because non-LM params differ across VLM families (projectors may
    live outside ``model.visual.*``). Raises ``NotImplementedError`` for unsupported
    families — safer than silently mis-skipping. Add a new entry when onboarding a
    new VLM family.

    MoE note: ``qwen3_vl_moe`` shares the Qwen VL patterns — its experts live under
    the same ``visual.*`` / language-tower split (see the module comment on
    ``_QWEN_VL_TYPES``).
    """
    if model_type in _QWEN_VL_TYPES:
        # Qwen2.5-VL / Qwen3-VL dense + MoE: the visual encoder AND merger/projector
        # both live under a ``visual.*`` subtree (merger is a submodule of visual —
        # see Qwen3VLForConditionalGeneration / Qwen2_5_VLForConditionalGeneration).
        # Every non-visual resolved key counts as an LM key (language_model layers,
        # norm, embed_tokens, top-level lm_head).
        #
        # The ``(?:model\.)*`` prefix makes both the loader-side Phase-5 skip AND
        # the VLMModel-side LM predicate tolerate three layouts uniformly:
        #
        #   1. Bare  (Qwen2.5-VL official HF class)          — ``visual.merger.*``,
        #      ``model.embed_tokens.*`` / ``lm_head.weight``.  See
        #      projects/cosmos3/vlm/scripts/convert_qwenvl_ckpt.py:101-118 which
        #      inspects ``state_dict()`` for keys starting with ``visual.merger``.
        #   2. One wrapper (Qwen3-VL official HF class)      — ``model.visual.*``,
        #      ``model.language_model.*`` / ``lm_head.weight``.
        #   3. Two+ wrappers (HFModel-shim-wrapped callers)  — ``model.model.visual
        #      .*`` etc., e.g. hf_model_test.py::test_vlm_load_hf_native_keys:644.
        #
        # A narrower regex (e.g. requiring a leading ``model.``) would either
        # reject valid Qwen2.5 visual keys in Phase-6 completeness OR misclassify
        # wrapper-layout visual keys as LM keys in the post-overlay safety check.
        skip_patterns = [r"^(?:model\.)*visual\..*"]
        compiled_skips = [re.compile(p) for p in skip_patterns]
        return (
            skip_patterns,
            lambda k: not any(r.match(k) for r in compiled_skips),
        )
    # Nemotron / InternVL / etc: projectors live outside ``model.visual.*``
    # (e.g. ``model.multi_modal_projector.*``, ``model.projector.*``), and lm_head
    # may be nested (``model.lm_head.weight``). The Qwen-shaped skip list would fail
    # Phase-6 completeness on those families; the Qwen-shaped predicate would misreport
    # a successful overlay as "0 language-model parameters". Fail loudly rather than
    # silently.
    raise NotImplementedError(
        f"VLMModel: backbone.pretrained_weights overlay not yet supported for "
        f"model_type={model_type!r}. Supported types: {sorted(_QWEN_VL_TYPES)}. "
        f"Add a new entry in _get_overlay_config() when onboarding a new VLM family "
        f"(see docs/superpowers/specs/2026-04-20-vlm-pretrain-weights-path-llm-design.md §7)."
    )


###################################################
# below are the load_model function for inference #
###################################################
# Thus these load_model functions are designed with less dependency.


def checkpoint_path_to_cached_path(
    path: str, cache_rootdir: str | None = None, *, load_ema_to_reg: bool = False
) -> str:
    """Cache S3 checkpoints by bucket, object key and the selected weight set."""
    if cache_rootdir is None:
        homedir = os.getenv("HOME") or ""
        cache_rootdir = osp.join(homedir, ".cache/cosmos-framework/checkpoints/")

    if path.startswith("s3://"):
        return osp.join(cache_rootdir, "ema" if load_ema_to_reg else "regular", path.removeprefix("s3://"))
    else:
        return path


def _is_safetensors_checkpoint(checkpoint_path: str, credential_path: str | None) -> bool:
    """Return True if ``checkpoint_path`` is a directory containing any ``*.safetensors`` shard.

    Probes the path (local or ``s3://`` / ``gs://``) via ``easy_io`` and
    short-circuits on the first ``.safetensors`` entry, so the cost is O(1)
    listing calls regardless of shard count.  Returns False for DCP
    checkpoints (which have ``.metadata`` + ``*.distcp`` files but no
    ``.safetensors``), for non-directory paths, and for any path where
    the listing call raises (treated as "definitely not safetensors" so
    the caller falls through to the legacy DCP path).
    """
    if checkpoint_path.startswith("s3://"):
        backend_args: dict[str, Any] | None = {
            "backend": "s3",
            "s3_credential_path": credential_path or "",
        }
    else:
        backend_args = None

    try:
        listing = easy_io.list_dir_or_file(
            checkpoint_path,
            list_dir=False,
            list_file=True,
            suffix="safetensors",
            recursive=False,
            backend_args=backend_args,
        )
        return next(iter(listing), None) is not None
    except Exception:
        return False


def _is_checkpoint_cache_ready(checkpoint_path: str) -> bool:
    """Return True when FileSystemWriter has published its completion metadata."""
    return osp.isfile(osp.join(checkpoint_path, ".metadata"))


def _install_pathlib_pickle_compat() -> None:
    """Load DCP metadata written by Python versions that use ``pathlib._local``."""
    sys.modules.setdefault("pathlib._local", pathlib)


class _CheckpointCacheAction(IntEnum):
    LOAD_CACHE = 0
    POPULATE_CACHE = 1
    ERROR = 2


def _is_distributed_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _dist_backend_device() -> torch.device:
    backend = str(dist.get_backend()).lower()
    if backend.endswith("nccl"):
        return torch.device("cuda", torch.cuda.current_device())
    else:
        return torch.device("cpu")


def _get_rank0_action(action: _CheckpointCacheAction) -> _CheckpointCacheAction:
    if not _is_distributed_initialized():
        return action

    action_tensor = torch.tensor(int(action), dtype=torch.int64, device=_dist_backend_device())  # []
    dist.broadcast(action_tensor, src=0)  # []
    return _CheckpointCacheAction(int(action_tensor.item()))


def _resolve_checkpoint_cache_action(
    checkpoint_cache_path: str,
    cache_lock_path: str,
    exit_stack: ExitStack,
) -> _CheckpointCacheAction:
    assert (not _is_distributed_initialized()) or (dist.get_rank() == 0), (
        "Only rank 0 should resolve checkpoint cache action"
    )

    if _is_checkpoint_cache_ready(checkpoint_cache_path):
        return _CheckpointCacheAction.LOAD_CACHE

    cache_lock_parent = osp.dirname(cache_lock_path)
    if cache_lock_parent:
        os.makedirs(cache_lock_parent, exist_ok=True)

    try:
        cache_lock = SoftReadWriteLock(
            cache_lock_path,
            heartbeat_interval=60,
            stale_threshold=3 * 60,
            poll_interval=1,
        )
    except TypeError:
        cache_lock = SoftReadWriteLock(cache_lock_path)
    exit_stack.enter_context(cache_lock.write_lock())

    # Re-check after waiting on the inter-process lock.
    if _is_checkpoint_cache_ready(checkpoint_cache_path):
        return _CheckpointCacheAction.LOAD_CACHE

    return _CheckpointCacheAction.POPULATE_CACHE


@contextmanager
def _checkpoint_cache_group_lock(
    checkpoint_cache_path: str,
    cache_lock_path: str,
) -> Iterator[_CheckpointCacheAction]:
    """Coordinate checkpoint cache population across distributed ranks."""
    action = _CheckpointCacheAction.ERROR
    rank0_error: Exception | None = None

    with ExitStack() as exit_stack:
        if not _is_distributed_initialized() or dist.get_rank() == 0:
            try:
                action = _resolve_checkpoint_cache_action(checkpoint_cache_path, cache_lock_path, exit_stack)
            except Exception as error:
                rank0_error = error
                action = _CheckpointCacheAction.ERROR

        action = _get_rank0_action(action)
        if action == _CheckpointCacheAction.ERROR:
            if rank0_error is not None:
                raise rank0_error
            raise RuntimeError("Rank 0 failed to resolve checkpoint cache action.")

        yield action


def _reload_pretrained_reasoner_after_checkpoint_load(model: torch.nn.Module) -> None:
    """Re-seed the reasoner pathway after a DCP load, mirroring the LoadPretrained
    callback that runs during training (inference does not run training callbacks).

    The decision is delegated entirely to the model's own gate in
    ``load_pretrained_model_if_needed``: this is a no-op unless the model was built
    with ``exclude_reasoner_weights_from_checkpoint=True`` (and pretrained weights
    enabled), i.e. the case where the DCP checkpoint deliberately omits the reasoner
    tower so it must be re-seeded from the pretrained source. For a normal checkpoint
    that already contains the reasoner, the model's gate evaluates to False and
    nothing is reloaded.

    ``has_resumable_checkpoint=True`` / ``has_load_path=False`` is load-bearing: it
    re-seeds the reasoner from the pretrained source while skipping the
    understanding->generation copy (the generation pathway was already populated by
    the DCP load). Passing ``has_load_path=True`` would instead force a reasoner
    reload even for non-excluded checkpoints, clobbering any fine-tuned reasoner
    weights restored from the DCP.
    """
    load_pretrained_model_if_needed = getattr(model, "load_pretrained_model_if_needed")
    load_pretrained_model_if_needed(
        has_resumable_checkpoint=True,
        has_load_path=False,
    )


def _load_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    credential_path: str | None,
    enable_gcs_patch_in_boto3: bool = False,
    load_ema_to_reg: bool = False,
    keys_to_skip_loading: list[str] | None = None,
) -> None:
    """
    Args:
        model: The model to load weights into
        checkpoint_path: Path to checkpoint (can be s3 or local path)
        credential_path: Path to S3 credentials (can be none if load local)
        enable_gcs_patch_in_boto3: Whether to enable GCS patch in boto3 for DCP loading from GCS
        load_ema_to_reg: Whether to load EMA weights into the regular (non-EMA) model parameters.
        keys_to_skip_loading: List of key substrings to skip when loading from checkpoint.
            Useful for loading pretrained checkpoints that are missing certain keys (e.g. action heads).
    """

    log.info(f"Loading model from {checkpoint_path}")
    start_time = time.time()

    state_dict = ModelWrapper(model).state_dict()
    if any(key.startswith("net_teacher.") for key in state_dict):
        log.info("Dropping net_teacher.* keys from inference load target; distillation checkpoints do not save them.")
        state_dict = {key: value for key, value in state_dict.items() if not key.startswith("net_teacher.")}

    _install_pathlib_pickle_compat()
    if checkpoint_path.startswith("s3://"):
        storage_reader = S3StorageReader(
            credential_path=credential_path or "",
            path=checkpoint_path,
            enable_gcs_patch_in_boto3=enable_gcs_patch_in_boto3,
        )
    elif checkpoint_path.startswith(("http://", "https://")):
        # DCP seeks to tensor offsets. A range-capable HTTP store can serve only the requested bytes.
        from cosmos_framework.checkpoint.storage.http_filesystem import HTTPStorageReader

        storage_reader = HTTPStorageReader(checkpoint_path)
    else:
        storage_reader = FileSystemReader(checkpoint_path)

    load_planner = CustomLoadPlanner(
        load_ema_to_reg=load_ema_to_reg,
        keys_to_skip_loading=keys_to_skip_loading or [],
    )

    dcp.load(
        state_dict=state_dict,
        storage_reader=storage_reader,
        planner=load_planner,
    )

    log.info(f"Successfully loaded model from {checkpoint_path}")
    log.info(f"Time taken to load model: {time.time() - start_time:.2f} seconds")


def _save_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    save_reg_to_ema: bool = False,
) -> None:
    """
    Args:
        model: The model to load weights into
        checkpoint_path: Path to cached checkpoint (can be s3 or local path)
        save_reg_to_ema: Whether to save regular (non-EMA) model parameters to EMA model parameters.
    """

    log.info(f"Saving model to {checkpoint_path}")
    start_time = time.time()

    state_dict = ModelWrapper(model).state_dict()

    assert not checkpoint_path.startswith("s3://"), "Cached checkpoint path must be local path"
    storage_writer = FileSystemWriter(checkpoint_path)

    save_planner = CustomSavePlanner(save_reg_to_ema=save_reg_to_ema, dedup_save_to_lowest_rank=True)

    dcp.save(
        state_dict=state_dict,
        storage_writer=storage_writer,
        planner=save_planner,
    )

    log.info(f"Successfully saved model to {checkpoint_path}")
    log.info(f"Time taken to save model: {time.time() - start_time:.2f} seconds")
