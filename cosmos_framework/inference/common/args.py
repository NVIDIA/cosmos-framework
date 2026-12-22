# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import contextlib
import contextvars
import glob
import hashlib
import itertools
import json
import os
import random
import re
import tempfile
import time
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Literal,
    NoReturn,
    TypeVar,
    overload,
    override,
)

import omegaconf
import pydantic
import tyro
import yaml
from omegaconf import OmegaConf
from typing_extensions import Self, assert_never
from tyro.conf import Suppress

from cosmos_framework.configs.base.config import Config
from cosmos_framework.inference.common.config import deserialize_config_dict, structure_config, unstructure_config
from cosmos_framework.inference.common.init import is_rank0 as is_rank0
from cosmos_framework.inference.common.public_model_config import load_model_config_from_hf_config
from cosmos_framework.utils.checkpoint_db import CheckpointDirHf
from cosmos_framework.utils.flags import TRAINING, StrEnum

if TYPE_CHECKING:
    from cosmos_framework.inference.common.inference import Inference

if TRAINING or TYPE_CHECKING:
    T = TypeVar("T")
    Training = Annotated[T, None]
else:
    Training = Suppress


IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"]
VIDEO_EXTENSIONS = [".mp4"]
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS + VIDEO_EXTENSIONS


# Retry transient download errors with exponential backoff (env-overridable).
_DOWNLOAD_MAX_ATTEMPTS = int(os.environ.get("COSMOS_DOWNLOAD_MAX_ATTEMPTS", "6"))
_DOWNLOAD_BACKOFF_BASE_S = float(os.environ.get("COSMOS_DOWNLOAD_BACKOFF_S", "4"))
_DOWNLOAD_BACKOFF_CAP_S = float(os.environ.get("COSMOS_DOWNLOAD_BACKOFF_CAP_S", "60"))

# Statuses not worth retrying.
_PERMANENT_HTTP_MARKERS = ("400 Bad Request", "401 Unauthorized", "403 Forbidden", "404 Not Found")


def _is_permanent_download_error(exc: BaseException) -> bool:
    if type(exc).__name__ in {"NotFoundError", "PermissionError"}:
        return True
    msg = str(exc)
    return any(marker in msg for marker in _PERMANENT_HTTP_MARKERS)


def _download_file_url(url: str, path: Path):
    """Download ``url`` to ``path``, retrying transient network/server errors."""
    from cosmos_framework.utils import log

    last_exc: BaseException | None = None
    for attempt in range(1, _DOWNLOAD_MAX_ATTEMPTS + 1):
        try:
            _download_file_url_once(url, path)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_permanent_download_error(exc) or attempt == _DOWNLOAD_MAX_ATTEMPTS:
                break
            delay = min(_DOWNLOAD_BACKOFF_CAP_S, _DOWNLOAD_BACKOFF_BASE_S * 2 ** (attempt - 1))
            delay += random.uniform(0, delay * 0.25)  # jitter
            log.warning(
                f"Download attempt {attempt}/{_DOWNLOAD_MAX_ATTEMPTS} for {url} failed "
                f"({type(exc).__name__}: {exc}); retrying in {delay:.1f}s."
            )
            time.sleep(delay)

    raise RuntimeError(f"Failed to download {url} after {_DOWNLOAD_MAX_ATTEMPTS} attempt(s)") from last_exc


_HF_HOST = "huggingface.co"


def _is_hf_url(url: str) -> bool:
    """Whether ``url`` points at a Hugging Face host (exact host or subdomain, not a substring match)."""
    host = urllib.parse.urlsplit(url).hostname or ""
    return host == _HF_HOST or host.endswith(f".{_HF_HOST}")


def _may_send_hf_token(url: str) -> bool:
    """Whether the Hugging Face token may be sent to ``url`` (https and a Hugging Face host)."""
    return urllib.parse.urlsplit(url).scheme == "https" and _is_hf_url(url)


class _HFRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop the token on redirects that leave Hugging Face or https (e.g. presigned CDN URLs need no token)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        # ``newurl`` is already absolute here: ``http_error_302`` joins it with the original URL.
        if new_req is not None and not _may_send_hf_token(newurl):
            new_req.remove_header("Authorization")
        return new_req


def _download_file_url_once(url: str, path: Path):
    if _is_hf_url(url):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme == "http":
            # Hugging Face redirects http to https anyway; upgrading first lets the token go over https only.
            url = parts._replace(scheme="https").geturl()
        _download_file_hf(url, path)
    else:
        import obstore

        base_url, file_name = url.rsplit("/", 1)
        store = obstore.store.from_url(base_url)
        result = obstore.get(store, file_name)
        with path.open("wb") as f:
            for chunk in iter(result):
                f.write(chunk)


def _download_file_hf(url: str, path: Path):
    """Download from HuggingFace, sending the token only to Hugging Face hosts over https."""
    url = url.replace("/blob/", "/resolve/")
    headers: dict[str, str] = {}
    if _may_send_hf_token(url):
        token = os.environ.get("HF_TOKEN")
        if not token:
            token_path = Path.home() / ".cache" / "huggingface" / "token"
            if token_path.is_file():
                token = token_path.read_text().strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    # Replaces the default redirect handler.
    with urllib.request.build_opener(_HFRedirectHandler).open(req) as resp, path.open("wb") as f:
        while chunk := resp.read(8192):
            f.write(chunk)


def _resolve_url_download(url: str, name: str) -> Path:
    """Fetch ``url`` to a local file and return its path.

    When ``COSMOS_DOWNLOAD_CACHE_DIR`` is set, downloads are cached there by URL
    and reused across runs; otherwise a fresh temp dir is used per download.
    """
    cache_root = os.environ.get("COSMOS_DOWNLOAD_CACHE_DIR")
    if not cache_root:
        local_path = Path(tempfile.mkdtemp()) / name
        _download_file_url(url, local_path)
        return local_path

    cache_dir = Path(cache_root)
    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    cache_path = cache_dir / f"{digest}-{name}"
    done_marker = Path(f"{cache_path}.done")
    if cache_path.exists() and done_marker.exists():
        return cache_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Atomic move so concurrent writers never observe a half-written file.
    tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    _download_file_url(url, tmp_path)
    os.replace(tmp_path, cache_path)
    done_marker.write_text(url)
    return cache_path


def _download_file(url: str, path: Path):
    if "://" not in url and Path(url).resolve() == path.resolve():
        return
    meta_path = Path(f"{path}.meta")
    if path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text())["url"] == url:
            return

    if "://" in url:
        # Download (optionally via the persistent cache) and symlink to the final
        # path. This keeps the output directory small.
        local_path = _resolve_url_download(url, path.name)
    else:
        local_path = Path(url)

    path.parent.mkdir(parents=True, exist_ok=True)
    # ``Path.exists`` follows symlinks, so a dangling symlink (e.g. one
    # pointing at a since-reaped ``/tmp`` target from a prior run) reports
    # False here and the unlink would be skipped — then ``symlink_to``
    # raises ``FileExistsError`` because the symlink entry itself still
    # exists.  ``unlink(missing_ok=True)`` removes the symlink/file when
    # present and no-ops when absent, covering all four cases (no entry,
    # regular file, valid symlink, broken symlink).
    path.unlink(missing_ok=True)
    path.symlink_to(local_path)
    meta_path.write_text(json.dumps({"url": url}))


@overload
def download_file(url: str, output_dir: Path, output_name: str) -> str: ...


@overload
def download_file(url: None, output_dir: Path, output_name: str) -> None: ...


def download_file(url, output_dir, output_name):
    """Download a file from a URL to a local path.

    * Skip if the file already exists.
    * Only download on rank 0.
    """
    if not url or "://" not in url:
        return url
    ext = Path(url).suffix.lower()
    download_path = output_dir / f"{output_name}{ext}"
    if is_rank0():
        _download_file(url, download_path)
    return str(download_path)


@overload
def path_to_str(v: Path | str) -> str: ...


@overload
def path_to_str(v: None) -> None: ...


def path_to_str(v):
    """Convert optional path to optional string."""
    if v is None:
        return None
    return str(v)


@overload
def str_to_path(v: Path | str) -> Path: ...


@overload
def str_to_path(v: None) -> None: ...


def str_to_path(v):
    if v is None:
        return None
    return Path(v)


_PydanticModelT = TypeVar("_PydanticModelT", bound=pydantic.BaseModel)


def _get_root_exception(exception: BaseException) -> BaseException:
    if exception.__cause__ is not None:
        return _get_root_exception(exception.__cause__)
    if exception.__context__ is not None:
        return _get_root_exception(exception.__context__)
    return exception


def handle_tyro_exception(exception: Exception) -> NoReturn:
    root_exception = _get_root_exception(exception)
    if isinstance(root_exception, pydantic.ValidationError):
        raise root_exception from None
    raise exception


_T = TypeVar("_T")


def tyro_cli(cls: type[_T], **kwargs) -> _T:
    kwargs.setdefault("console_outputs", is_rank0())
    try:
        return tyro.cli(cls, **kwargs)
    except Exception as e:
        handle_tyro_exception(e)


def _resolve_path(v: Path) -> Path:
    """Resolve path to absolute."""
    return v.expanduser().absolute()


def _resolve_file_or_url(v: str) -> str:
    """Validate a file path or URL. URLs pass through; local paths must exist and are resolved to absolute."""
    if v.startswith(("http://", "https://", "s3://")):
        return v
    p = Path(v).expanduser().absolute()
    if not p.is_file():
        raise ValueError(f"Path does not point to a file: {v}")
    return str(p)


ResolvedPath = Annotated[Path, pydantic.AfterValidator(_resolve_path)]
ResolvedFilePath = Annotated[pydantic.FilePath, pydantic.AfterValidator(_resolve_path)]
ResolvedFilePathOrUrl = Annotated[str, pydantic.AfterValidator(_resolve_file_or_url)]
ResolvedDirectoryPath = Annotated[pydantic.DirectoryPath, pydantic.AfterValidator(_resolve_path)]


class ArgsBase(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    @classmethod
    def from_files(cls, paths: list[Path]) -> list[Self]:
        return from_files(cls, paths)


_ArgsT = TypeVar("_ArgsT", bound=ArgsBase)


class OverridesBase(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    @classmethod
    def from_files(cls, paths: list[Path], *, overrides: pydantic.BaseModel | None = None) -> list[Self]:
        return from_files(cls, paths, overrides=overrides)

    def download(self, output_dir: Path):
        """Download all urls."""
        pass

    def _build(self, target: type[_ArgsT], **kwargs) -> _ArgsT:
        """Build arguments from overrides."""
        return target.model_validate(self.model_dump() | kwargs, extra="ignore")


_OverridesT = TypeVar("_OverridesT", bound=OverridesBase)


class ConfigFileType(StrEnum):
    """Config file type."""

    MODULE = "module"
    """Hydra config store module."""
    YAML = "yaml"
    """Hydra config yaml."""
    JSON = "json"
    """Hugging Face model json."""

    @classmethod
    def from_path(cls, path: str) -> Self:
        suffix = Path(path).suffix.lower()
        if suffix == ".py":
            return cls("module")
        if suffix in [".yaml", ".yml"]:
            return cls("yaml")
        if suffix == ".json":
            return cls("json")
        raise ValueError(f"Invalid config file: {path}")


def _hf_config_has_model_section(config_path: Path) -> bool:
    """Return whether an HF 'config.json' carries the Cosmos3 'model' section."""
    try:
        config_dict = json.loads(config_path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config_dict, dict) and isinstance(config_dict.get("model"), dict)


def _hf_repository_from_checkpoint_dir(checkpoint_dir: Path) -> str | None:
    """Recover the Hugging Face repository a local checkpoint directory was published under.

    'convert_model_to_diffusers' stamps every component in
    'modular_model_index.json' with the source repo id. Unlike the directory
    name it survives a copy or rename, so it is the only dependable way to map a
    downloaded checkpoint directory back onto its registry entry.

    Returns None when the file is absent, unreadable, or does not agree on a
    single repository.
    """
    try:
        index = json.loads((checkpoint_dir / "modular_model_index.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(index, dict):
        return None
    repositories = {
        component[2]["pretrained_model_name_or_path"]
        for component in index.values()
        if isinstance(component, list)
        and len(component) == 3
        and isinstance(component[2], dict)
        and isinstance(component[2].get("pretrained_model_name_or_path"), str)
    }
    if len(repositories) != 1:
        return None
    return repositories.pop()


def _validate_config_file(v: str) -> str:
    config_file_type = ConfigFileType.from_path(v)
    if config_file_type == ConfigFileType.MODULE:
        # Relative module path
        return v

    # Absolute file path
    p = Path(v).expanduser().absolute()
    if not p.is_file():
        raise ValueError(f"Config file does not exist: {v}")
    return str(p)


ConfigFile = Annotated[str, pydantic.AfterValidator(_validate_config_file)]


def _normalize_dotlist_overrides(overrides: list[str]) -> list[str]:
    """Normalize Tyro list-string dotlist overrides.

    Tyro parses ``--experiment-overrides "[a=b]"`` as a single string that
    still includes the brackets. Convert that documented form to the dotlist
    entries OmegaConf expects.
    """
    normalized = []
    for override_str in overrides:
        stripped = override_str.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            parsed = OmegaConf.create(stripped)
            if not isinstance(parsed, omegaconf.ListConfig):
                raise ValueError(f"Expected bracketed experiment override list, got {override_str!r}")
            normalized.extend(str(item) for item in parsed)
        else:
            normalized.append(override_str)
    return normalized


class ConfigArgs(ArgsBase):
    config_file: ConfigFile
    config_file_type: ConfigFileType
    experiment: str
    experiment_overrides: list[str]

    def load_config(self) -> Config:
        """Load Hydra config."""
        from cosmos_framework.inference.common.config import load_config

        experiment_overrides = _normalize_dotlist_overrides(self.experiment_overrides)
        match self.config_file_type:
            case ConfigFileType.MODULE:
                return load_config(self.config_file, self.experiment, overrides=experiment_overrides)
            case ConfigFileType.YAML | ConfigFileType.JSON:
                config_dict = deserialize_config_dict(Path(self.config_file))
                overrides_omegaconf = OmegaConf.from_dotlist(experiment_overrides)
                config_omegaconf = OmegaConf.merge(config_dict, overrides_omegaconf)
                config = structure_config(config_omegaconf)
                assert isinstance(config, Config)
                return config
            case _:
                assert_never(self.config_file_type)

    def load_model_config_dict(self) -> dict:
        """Load model config dict."""
        match self.config_file_type:
            case ConfigFileType.MODULE:
                return unstructure_config(self.load_config().model)
            case ConfigFileType.YAML | ConfigFileType.JSON:
                config_dict = deserialize_config_dict(Path(self.config_file))
                # Check for 'model' before merging: 'experiment_overrides' are
                # dotlists rooted at 'model.', so merging first synthesizes a
                # 'model' section out of the overrides alone. That defeats the
                # guard in 'load_model_config_from_hf_config' and turns a
                # missing architecture into a much later, opaque failure deep in
                # model construction (e.g. omegaconf "Missing key ema").
                if "model" not in config_dict:
                    raise KeyError(
                        f"Config file has no 'model' section, so it does not describe a Cosmos3 model "
                        f"architecture: {self.config_file}. Pass '--config-file' with a Cosmos3 model config "
                        f"(e.g. one of 'cosmos_framework/inference/configs/model/*.yaml')."
                    )
                experiment_overrides = _normalize_dotlist_overrides(self.experiment_overrides)
                overrides_omegaconf = OmegaConf.from_dotlist(experiment_overrides)
                config_dict = OmegaConf.to_container(OmegaConf.merge(config_dict, overrides_omegaconf), resolve=False)
                assert isinstance(config_dict, dict)
                return load_model_config_from_hf_config(config_dict)
            case _:
                assert_never(self.config_file_type)

    def load_model_config(self) -> omegaconf.DictConfig:
        """Load model config."""
        return structure_config(self.load_model_config_dict(), omegaconf.DictConfig)


DEFAULT_CONFIG_FILE = "cosmos_framework/configs/base/config.py"


class ConfigOverrides(OverridesBase):
    """Hydra config arguments."""

    config_file: Training[ConfigFile] = DEFAULT_CONFIG_FILE
    """Hydra config store module, Hydra config yaml file, or Hugging Face model json file."""
    config_file_type: Suppress[ConfigFileType | None] = None
    """Hydra config file type."""
    experiment: Training[str] = ""
    """Hydra experiment name."""
    experiment_overrides: Training[list[str]] = pydantic.Field(default_factory=list)
    """Hydra experiment overrides."""

    def _build_config(self) -> None:
        self.experiment_overrides = _normalize_dotlist_overrides(self.experiment_overrides)
        self.config_file_type = ConfigFileType.from_path(self.config_file)

    def build_config(self) -> ConfigArgs:
        self._build_config()
        return self._build(ConfigArgs)


class CheckpointType(StrEnum):
    """Checkpoint type."""

    HF = "hf"
    """Hugging Face checkpoint."""
    DCP = "dcp"
    """DCP checkpoint."""

    @classmethod
    def from_path(cls, path: Path) -> Self:
        transformer_path = path / "transformer"
        has_root_hf_weights = any(path.glob("*.safetensors")) or any(path.glob("*.safetensors.index.json"))
        has_diffusers_hf_weights = (path / "model_index.json").is_file() and (
            any(transformer_path.glob("*.safetensors")) or any(transformer_path.glob("*.safetensors.index.json"))
        )
        has_hf_weights = has_root_hf_weights or has_diffusers_hf_weights
        if has_hf_weights:
            has_hf_config = (path / "config.json").is_file() or (
                has_diffusers_hf_weights and (transformer_path / "config.json").is_file()
            )
            if not has_hf_config:
                raise ValueError(f"Invalid Hugging Face checkpoint: {path}")
            return cls("hf")
        if any(path.glob("*.distcp")):
            if not (path / ".metadata").exists():
                raise ValueError(f"Invalid DCP checkpoint: {path}")
            return cls("dcp")
        raise ValueError(f"Unknown checkpoint type: {path}")


class CheckpointConfig(pydantic.BaseModel):
    """Checkpoint config."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    model_memory_bytes: int | None = None
    """Approximate model size in bytes.

    Used for automatic sharding.
    """

    config_file: ConfigFile
    """Path to config file."""
    s3_uri: str = ""
    """Optional operator-supplied checkpoint S3 URI."""
    hf: CheckpointDirHf
    """Config for checkpoint on Hugging Face."""

    vlm_processor_from_checkpoint: bool = False
    """When True, load the VLM text/vision processor from the checkpoint's own
    bundled files (its local download directory) instead of the repository
    hardcoded in the model config's ``vlm_config.tokenizer`` node.

    Set this only for self-contained checkpoints that ship their own processor
    at the repository root (e.g. the task-specialized Text2Image / Image2Video
    diffusers checkpoints). Avoids a redundant download of the base model repo
    just to obtain the tokenizer.
    """

    experiment_overrides: tuple[str, ...] = ()
    """Config defaults required by this checkpoint.

    These are applied before command-line experiment overrides so callers can
    still override a checkpoint default explicitly.
    """

    def download(self) -> str:
        return self.hf.download()

    @property
    def pretrained_kwargs(self) -> dict[str, Any]:
        return dict(
            pretrained_model_name_or_path=self.hf.repository,
            subfolder=self.hf.subdirectory,
            revision=self.hf.revision,
        )


class CheckpointArgs(ConfigArgs):
    checkpoint_path: str

    checkpoint_type: CheckpointType
    model_memory_bytes: int | None

    checkpoint_hf: CheckpointDirHf | None
    vlm_processor_from_checkpoint: bool = False

    credential_path: str
    use_ema_weights: bool
    checkpoint_cache_dir: Path | None

    def download_checkpoint(self) -> Path:
        if self.checkpoint_hf is not None:
            return Path(self.checkpoint_hf.download())
        if "://" in self.checkpoint_path:
            raise ValueError(f"Invalid checkpoint path: {self.checkpoint_path}")
        return Path(self.checkpoint_path)

    @pydantic.model_validator(mode="after")
    def _validate_checkpoint(self) -> Self:
        if self.checkpoint_type == CheckpointType.DCP:
            if not self.config_file:
                raise ValueError("'config_file' is required")
            if self.config_file_type == ConfigFileType.MODULE and not self.experiment:
                raise ValueError("'experiment' is required")
        return self


class CheckpointOverrides(ConfigOverrides):
    """Checkpoint arguments."""

    checkpoint_path: str
    """Model name or path.

    * Model name: Cosmos3-Nano
    * Local path: /path/to/checkpoint
    """

    checkpoint_type: Suppress[CheckpointType | None] = None
    """Checkpoint type."""
    model_memory_bytes: Suppress[int | None] = None
    """Approximate model size in bytes."""

    checkpoint_hf: Suppress[CheckpointDirHf | None] = None
    """Hugging Face checkpoint directory."""
    vlm_processor_from_checkpoint: Suppress[bool] = False
    """Load the VLM processor from the loaded checkpoint instead of a hardcoded repo."""

    credential_path: Training[str] = "credentials/gcp_checkpoint.secret"
    """Path to S3 credentials file for remote checkpoint loading."""
    use_ema_weights: Training[bool] = True
    """If True, use EMA weights. Otherwise, use regular weights."""
    checkpoint_cache_dir: Training[Path | None] = None
    """Directory for caching S3 checkpoints."""

    def _resolve_local_hf_config_file(self, checkpoint_dir: Path, *, checkpoints: dict[str, CheckpointConfig]) -> None:
        """Point 'config_file' at the model config for a local HF checkpoint directory.

        A copy of a registered repository resolves to that entry's model config,
        the same one a registered '--checkpoint-path' name resolves to. The two
        spellings of the same checkpoint must not resolve differently, and the
        registered config is the authority: a published repository's own
        'config.json' can be an older snapshot of the architecture
        (nvidia/Cosmos3-Nano omits 'include_visual' and names the text-only
        processor) or carry no 'model' section at all (nvidia/Cosmos3-Edge).

        Anything else falls back to the directory's own 'config.json', which is
        the only description available for a checkpoint we do not publish.
        """
        repository = _hf_repository_from_checkpoint_dir(checkpoint_dir)
        registered = next(
            (checkpoint for checkpoint in checkpoints.values() if checkpoint.hf.repository == repository),
            None,
        )
        if registered is not None:
            # Adopt the registry entry's architecture and load-time settings, but
            # not its 'hf' download spec: the weights are the local directory.
            self.config_file = registered.config_file
            self.model_memory_bytes = registered.model_memory_bytes
            self.vlm_processor_from_checkpoint = registered.vlm_processor_from_checkpoint
            for value in reversed(registered.experiment_overrides):
                if value not in self.experiment_overrides:
                    self.experiment_overrides.insert(0, value)
            return

        local_config = checkpoint_dir / "config.json"
        if _hf_config_has_model_section(local_config):
            self.config_file = str(local_config)
            return

        known = ", ".join(sorted(checkpoints)) or "<none>"
        raise ValueError(
            f"Could not determine which model config describes checkpoint directory: {checkpoint_dir}. "
            f"Its 'config.json' has no 'model' section, and "
            + (
                f"the repository it records ({repository}) is not a registered checkpoint."
                if repository is not None
                else "it records no source repository to match against a registered checkpoint."
            )
            + f" Registered checkpoints: {known}. Pass '--config-file' with the Cosmos3 model config that "
            f"matches this checkpoint (one of 'cosmos_framework/inference/configs/model/*.yaml'), or pass "
            f"a registered checkpoint name as '--checkpoint-path'."
        )

    def _build_checkpoint(self, checkpoints: dict[str, CheckpointConfig]):
        self.experiment_overrides = _normalize_dotlist_overrides(self.experiment_overrides)
        # Detect checkpoint type
        if self.checkpoint_path in checkpoints:
            self.checkpoint_type = CheckpointType.HF
            checkpoint = checkpoints[self.checkpoint_path]
            self.model_memory_bytes = checkpoint.model_memory_bytes
            self.config_file = checkpoint.config_file
            self.checkpoint_hf = checkpoint.hf
            self.vlm_processor_from_checkpoint = checkpoint.vlm_processor_from_checkpoint
            for value in reversed(checkpoint.experiment_overrides):
                if value not in self.experiment_overrides:
                    self.experiment_overrides.insert(0, value)
        elif self.checkpoint_path.startswith("s3://"):
            self.checkpoint_type = CheckpointType.DCP
            self.checkpoint_path = self.checkpoint_path.rstrip("/")
            # Strip '/model' suffix, since it isn't included in checkpoint_db.
            # Automatically added during checkpoint load by
            # 'cosmos_framework.utils.generator.model_loader.load_model_from_checkpoint'.
            if not self.checkpoint_path.endswith("/model"):
                self.checkpoint_path = self.checkpoint_path + "/model"
        else:
            checkpoint_dir = Path(self.checkpoint_path).expanduser().absolute()
            if not checkpoint_dir.is_dir():
                raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir}")
            if (checkpoint_dir / "model").is_dir():
                checkpoint_dir = checkpoint_dir / "model"
            self.checkpoint_path = str(checkpoint_dir)
            self.checkpoint_type = CheckpointType.from_path(checkpoint_dir)
            # Local HF dir with no explicit --config-file: resolve the same
            # registered model config the registry branch above would use. Left
            # alone, config_file stays at the default .py module, which needs a
            # Hydra experiment that a local HF dir cannot supply ->
            # MissingConfigException("experiment/").
            if self.checkpoint_type == CheckpointType.HF and self.config_file == DEFAULT_CONFIG_FILE:
                self._resolve_local_hf_config_file(checkpoint_dir, checkpoints=checkpoints)
        self.config_file_type = ConfigFileType.from_path(self.config_file)

        if self.checkpoint_type == CheckpointType.DCP and self.config_file_type == ConfigFileType.MODULE:
            # Infer missing values from checkpoint path
            if not self.experiment:
                pattern = r"/(?P<experiment>[\w-]+)/checkpoints/iter_(?P<iter>\d+)/"
                match = re.search(pattern, f"/{self.checkpoint_path}/")
                if match is None:
                    raise ValueError(f"Could not infer experiment from checkpoint path: {self.checkpoint_path}")
                if not self.experiment:
                    self.experiment = match.group("experiment")

        experiment_overrides = [
            f"checkpoint.load_from_object_store.enabled={self.checkpoint_path.startswith('s3://')}",
            # Pretrained weights are only needed for training.
            # See 'cosmos_framework.configs.base.config.Config._set_skip_pretrained_if_checkpoint_exists()'.
            "model.config.vlm_config.pretrained_weights.enabled=False",
            "model.config.diffusion_expert_config.load_weights_from_pretrained=False",
        ]
        for v in experiment_overrides:
            if v not in self.experiment_overrides:
                self.experiment_overrides.insert(0, v)

    def build_checkpoint(self, *, checkpoints: dict[str, CheckpointConfig]) -> CheckpointArgs:
        self._build_checkpoint(checkpoints=checkpoints)
        self._build_config()
        return self._build(CheckpointArgs)


ParallelismPreset = Literal["throughput", "latency"]
CfgpSize = Annotated[int, pydantic.Field(ge=1, le=2)]
AttentionIOLayout = Literal["sequence_sharded", "replicated"]
CompiledRegion = Literal["all", "language"]
CudaGraphScope = Literal["block", "forward"]
ARPostSaturationMode = Literal[
    "default",
    "static-compile",
    "cuda-graph",
]

# Low-precision quantization method to apply to the model at load time.
# One of ``mxfp8`` / ``nvfp4`` / ``fp8``, or ``None`` (default) to disable.
# Routed to the VFM model loader, which selects an FSDP-compatible
# (module-swap) path when sharded (``dp_shard_size > 1``) and an in-place
# path when replicated (``dp_shard_size == 1``). All methods are only
# supported on the replicated path. ``mxfp8`` / ``nvfp4`` require Blackwell
# (sm_100); ``fp8`` (e4m3 dynamic-activation + fp8-weight) also runs on
# Hopper (sm_90) and Ada (sm_89).
QuantizationMethod = Literal["mxfp8", "nvfp4", "fp8"]

# Scaling granularity for the ``fp8`` method: ``per_row`` (rowwise scales,
# better accuracy) or ``per_tensor`` (single scale per tensor, slightly
# faster). Ignored by ``mxfp8`` / ``nvfp4``, which use fixed block-scaled formats.
QuantizationGranularity = Literal["per_row", "per_tensor"]


class QuantizationArgs(ArgsBase):
    """Low-precision quantization arguments applied to the model at load time."""

    quantization_method: QuantizationMethod | None
    quantization_fp8_granularity: QuantizationGranularity
    quantization_include_regex: list[str]
    quantization_exclude_regex: list[str]
    mixed_precision_first_steps: int
    mixed_precision_last_steps: int
    mixed_precision_reasoner_policy: Literal["high_precision", "base_precision"]
    mixed_precision_w8a16_cache: Literal["none", "generation", "all", "cpu_block", "gpu_block"]


class QuantizationOverrides(OverridesBase):
    quantization_method: QuantizationMethod | None = None
    """Quantization method (``mxfp8`` / ``nvfp4`` / ``fp8``), or ``None`` to disable.

    Post-training quantization (PTQ) is applied in-place to the model at load
    time, only when FSDP sharding is disabled. ``mxfp8`` / ``nvfp4`` require
    Blackwell architectures; ``fp8`` also runs on Hopper (sm_90) and Ada (sm_89).
    """
    quantization_fp8_granularity: QuantizationGranularity = "per_row"
    """Scaling granularity for the ``fp8`` method: ``per_row`` (rowwise, better
    accuracy) or ``per_tensor`` (single scale, slightly faster). Ignored by
    ``mxfp8`` / ``nvfp4``."""
    quantization_include_regex: list[str] = ["language_model.model.layers"]
    """Regexes matched against module FQNs; a Linear is quantized only if it matches one (empty = all)."""
    quantization_exclude_regex: list[str] = pydantic.Field(default_factory=list)
    """Regexes matched against module FQNs; a Linear is skipped if it matches any."""
    mixed_precision_first_steps: int = pydantic.Field(default=0, ge=0)
    """ModelOpt FP8 checkpoints only: run the first N diffusion steps with 16-bit
    activations (W8A16) instead of FP8 activations (W8A8). 0 disables."""
    mixed_precision_last_steps: int = pydantic.Field(default=0, ge=0)
    """ModelOpt FP8 checkpoints only: run the last N diffusion steps with W8A16."""
    mixed_precision_reasoner_policy: Literal["high_precision", "base_precision"] = "high_precision"
    """Understanding-pathway precision when mixed precision is enabled:
    high_precision keeps reasoner linears on W8A16 for every step."""
    mixed_precision_w8a16_cache: Literal["none", "generation", "all", "cpu_block", "gpu_block"] = "none"
    """W8A16 dense-weight source: none (default) dequantizes per call and works
    everywhere, including FSDP-sharded runs, at wall time indistinguishable from
    the cached modes; generation/all hold resident BF16 caches; gpu_block/
    cpu_block stream per-layer double buffers. FSDP-sharded runs support only
    none."""

    def build_quantization(self) -> QuantizationArgs:
        return self._build(QuantizationArgs)


class ParallelismArgs(ArgsBase):
    """Parallelism arguments."""

    dp_replicate_size: pydantic.PositiveInt
    dp_shard_size: pydantic.PositiveInt
    tp_size: pydantic.PositiveInt
    cp_size: pydantic.PositiveInt
    attention_io_layout: AttentionIOLayout
    cfgp_size: CfgpSize
    use_torch_compile: bool
    use_cuda_graphs: bool
    cuda_graph_scope: CudaGraphScope
    compiled_region: CompiledRegion
    compile_dynamic: bool
    ar_post_saturation_mode: ARPostSaturationMode
    use_separate_pipeline_vision_decode_gpu: bool
    use_vae_encode_compile: bool
    use_vae_decode_compile: bool

    @property
    def world_size(self) -> int:
        return max(
            self.dp_replicate_size * self.dp_shard_size,
            self.cp_size * self.cfgp_size,
        )


class ParallelismOverrides(OverridesBase):
    parallelism_preset: ParallelismPreset = "latency"
    """Preset for automatic sharding."""
    device_memory_utilization: Training[float] = pydantic.Field(default=0.75, ge=0.0, le=1.0)
    """Fraction of device memory to use for model weights.

    Used for automatic sharding.
    """

    dp_replicate_size: pydantic.NonNegativeInt = 1
    """Data parallel size."""
    dp_shard_size: pydantic.NonNegativeInt = 1
    """FSDP size."""
    tp_size: pydantic.NonNegativeInt = 1
    """Tensor parallel size."""
    cp_size: pydantic.NonNegativeInt = 1
    """Context parallel size."""
    attention_io_layout: AttentionIOLayout = "sequence_sharded"
    """Tensor layout at the attention boundary under context parallelism.

    Both layouts can execute the attention kernel with head-sharded Q/K/V.
    ``sequence_sharded`` keeps surrounding projections/MLP on sequence shards
    and uses Ulysses-style all-to-all before and after attention.
    ``replicated`` keeps current-frame hidden states replicated, slices local
    heads directly before attention, then reduces/gathers attention output so
    surrounding ops see replicated hidden states.
    """
    cfgp_size: CfgpSize | Literal[0] = 1
    """CFG (Classifier Free Guidance) parallel size.

    If set to 1, runs conditional and unconditional guidance on the same GPU.
    If set to 2, parallelizes conditional and unconditional guidance onto two GPUs.
    """

    use_torch_compile: bool = True
    """Whether to use torch compile."""
    use_cuda_graphs: bool = True
    """Whether to use CUDA graphs."""
    cuda_graph_scope: CudaGraphScope = "block"
    """CUDA-graph granularity for AR inference: "block" = one inductor CUDA-graph tree per decoder
    block; "forward" = one explicit graph per whole AR forward (static-shape KV path)."""
    compiled_region: CompiledRegion = "all"
    """Torch compile region."""
    compile_dynamic: bool = True
    """Compile with symbolic-shape kernels (maps to ``torch.compile(dynamic=...)``).

    Defaults to ``True`` for backward compatibility with training, which can
    see varying shapes across batches.  Setting to ``False`` produces faster
    kernels when the shapes are stable (e.g. single-prompt AR inference), at
    the cost of a recompile on shape change.
    """
    ar_post_saturation_mode: ARPostSaturationMode = "default"
    """AR inference post-saturation execution mode.

    ``default`` preserves the global ``use_torch_compile`` / ``use_cuda_graphs``
    behavior. ``static-compile`` keeps that behavior before the rolling KV window
    saturates, then routes AR decoder layers through a separate static
    torch.compile path after saturation. ``cuda-graph`` additionally captures
    coarse full-model denoise and KV-refresh graphs after saturation.
    """
    use_separate_pipeline_vision_decode_gpu: bool = False
    """Whether to place pipeline vision decode on a spare local GPU when one is available."""
    use_vae_encode_compile: bool = False
    """AOT-compile Wan VAE encoder chunks at startup for --resolution and --aspect-ratio.

    Other input shapes fall back to eager encoding. Startup compilation is best amortized
    over multiple samples in the same process. Independent of --use-torch-compile.
    """
    use_vae_decode_compile: bool = False
    """Statically compile steady-state Wan VAE decoder slices on first use.

    Independent of --use-torch-compile; disabled by default to avoid first-video overhead.
    """

    def _build_parallelism(self, world_size: int | None, local_world_size: int | None, device_memory_bytes: int | None):
        if self.use_vae_encode_compile and self.use_separate_pipeline_vision_decode_gpu:
            raise ValueError(
                "--use-vae-encode-compile binds the encoder to this rank's GPU and cannot be combined with "
                "--use-separate-pipeline-vision-decode-gpu."
            )
        if not self.dp_replicate_size:
            self.dp_replicate_size = 1
        if not self.dp_shard_size:
            self.dp_shard_size = 1
        if not self.tp_size:
            self.tp_size = 1
        if not self.cp_size:
            self.cp_size = 1
        if not self.cfgp_size:
            self.cfgp_size = 1

    def build_parallelism(
        self, world_size: int | None = None, local_world_size: int | None = None, device_memory_bytes: int | None = None
    ) -> ParallelismArgs:
        self._build_parallelism(
            world_size=world_size, local_world_size=local_world_size, device_memory_bytes=device_memory_bytes
        )
        return self._build(ParallelismArgs)


class GuardrailArgs(ArgsBase):
    """Guardrail arguments."""

    guardrails: bool
    offload_guardrail_models: bool
    video_guardrail: bool = pydantic.Field(default=True, exclude=True)
    """Build the video guardrail runner.

    Runtime-only policy field. It has no ``GuardrailOverrides`` counterpart on
    purpose: exposing a CLI flag that disables face blurring for generative runs
    would be a safety footgun, so only the reasoner-only path sets it False.

    ``exclude=True`` keeps it out of ``model_dump()`` because ``SetupArgs`` dumps
    must round-trip back through ``SetupOverrides``, which forbids extra keys
    (see ``args_test.test_setup_args``). Anything that rebuilds args from a dump
    therefore gets the safe default of building the runner.
    """


class GuardrailOverrides(OverridesBase):
    guardrails: bool = True
    """Enable guardrails."""
    offload_guardrail_models: bool = False
    """Offload guardrail models to CPU."""


class SetupArgs(ABC, CheckpointArgs, ParallelismArgs, QuantizationArgs, GuardrailArgs):
    output_dir: ResolvedPath
    keep_going: bool
    skip_invalid_samples: bool
    debug: bool
    profile: bool
    benchmark: bool
    warmup: pydantic.NonNegativeInt
    num_iterations: pydantic.PositiveInt
    max_model_len: pydantic.PositiveInt | None
    max_num_seqs: pydantic.PositiveInt | None
    enable_cpu_offload: bool
    enable_layerwise_offload: bool
    prefill_text_kv: bool
    use_batched_cfg: bool
    diffusion_cache: bool
    diffusion_cache_thresh: float | None
    diffusion_cache_residual_order: int | None
    diffusion_cache_max_consecutive_cached: pydantic.NonNegativeInt | None
    cudnn_deterministic: bool | None

    # Subclass must implement these fields/methods
    # ------------------------------------------------------------
    sample_overrides: pydantic.BaseModel

    @classmethod
    @abstractmethod
    def get_sample_overrides_cls(cls) -> type["SampleOverrides"]:
        """Get sample overrides class."""

    @classmethod
    @abstractmethod
    def get_sample_args_cls(cls) -> type["SampleArgs"]:
        """Get sample arguments class."""

    @classmethod
    @abstractmethod
    def get_inference_cls(cls) -> type["Inference"]:
        """Get inference class."""

    @classmethod
    def get_variant(cls) -> str:
        return cls.model_fields["variant"].default


class SetupOverrides(ABC, CheckpointOverrides, ParallelismOverrides, QuantizationOverrides, GuardrailOverrides):
    """Inference setup arguments."""

    output_dir: Annotated[ResolvedPath | None, tyro.conf.arg(aliases=("-o",))] = None
    """Output directory."""
    keep_going: bool = False
    """Continue after per-sample errors. Input preparation failures write a
    status='error' sample_outputs.json; valid samples in later batches still run.
    Unexpected runtime/CUDA errors during input preparation remain fatal."""
    skip_invalid_samples: bool = False
    """If True, skip samples whose modality (e.g. action, sound) is not supported by the
    loaded model and emit a ``status='skip'`` output instead of raising. Useful for tests
    and examples that exercise multiple modalities against checkpoints with varying support."""
    debug: bool = False
    """If True, enable debug outputs."""
    profile: bool = False
    """Run profiler and save report to output directory."""
    benchmark: bool = False
    """If set, measures and reports inference runtime (disables tqdm)."""
    warmup: pydantic.NonNegativeInt = 0
    """Number of warmup generations before each sample."""
    num_iterations: pydantic.PositiveInt = 1
    """Number of benchmark generations to run after warmup."""
    max_model_len: pydantic.PositiveInt | None = None
    """Maximum total tokens per batch.  When set, samples are packed into
    batches by token count."""
    max_num_seqs: pydantic.PositiveInt | None = 1
    """Maximum number of sequences per batch.  When set, samples are packed into
    batches by number of sequences."""
    enable_cpu_offload: bool = False
    """Swap reasoner/generator blocks through CPU (single GPU, no CUDA graphs).
    Loads network weights on CPU and prepares text K/V in the first forward. VAE and heads remain resident."""
    enable_layerwise_offload: bool = False
    """Stream reasoner/generator layers from pinned CPU memory with asynchronous prefetch.
    Single GPU, no CUDA graphs or runtime quantization; supports ModelOpt FP8 checkpoints.
    Mutually exclusive with enable_cpu_offload."""
    prefill_text_kv: bool = False
    """Prepare text K/V inside the first forward (single GPU, two-way attention, no CUDA graphs).
    Enabled automatically by either CPU offload mode."""
    use_batched_cfg: bool = False
    """Run conditional and unconditional CFG branches as a single batched forward of
    size 2N instead of two sequential N-forwards. Disabled by default because
    long or high-resolution workloads can already saturate the GPU and batching
    increases peak activation memory. Enable with ``--use-batched-cfg`` for
    underutilized workloads. It is automatically disabled with a warning when
    cfg-parallel (``cfgp_size > 1``) is selected."""
    diffusion_cache: bool = False
    """Enable the diffusion-time inference cache.
    Shared inference setup disables the cache by default. The inference CLI enables
    it by default; pass ``--no-diffusion-cache`` to disable it. Caching is based on
    SeaCache: Spectral-Evolution-Aware Cache for Accelerating Diffusion Models
    (https://arxiv.org/abs/2602.18993). Autoregressive and KV-cache generation
    bypass the cache automatically. Quantized inference (ModelOpt FP8 checkpoints,
    ``--quantization-method`` mxfp8/nvfp4/fp8) follows the same cache setting.
    """
    diffusion_cache_thresh: float | None = None
    """Accumulated relative-L1 threshold (``diffusion_cache_thresh``), shared by the
    conditional and unconditional pathways. Larger values allow more skipping at
    the cost of lower fidelity. ``None`` uses the ``DiffusionCache.Config`` default
    (0.25). Only takes effect when diffusion cache is enabled."""
    diffusion_cache_residual_order: int | None = None
    """Polynomial order for extrapolating the generation residual on a skipped step via
    Newton divided differences: 0 = constant reuse, 1 = linear, 2 = quadratic.
    ``None`` uses the default (1).  Only used when diffusion cache is enabled."""
    diffusion_cache_max_consecutive_cached: pydantic.NonNegativeInt | None = None
    """Maximum consecutive residual reuses per CFG pathway before forcing a full
    evaluation. ``0`` disables the limit and ``None`` uses the cache default (2).
    Only used when diffusion cache is enabled."""
    cudnn_deterministic: bool | None = None
    """Override cuDNN convolution determinism and autotuning during model setup.
    ``True`` sets ``cudnn.deterministic=True`` and ``cudnn.benchmark=False`` for
    reproducible kernel selection across process restarts; ``False`` enables
    cuDNN autotuning (``cudnn.deterministic=False``, ``cudnn.benchmark=True``).
    ``None`` keeps the loader default (autotuning for HF/frozen-config checkpoints,
    or the experiment's ``trainer.cudnn`` settings for module-config DCP)."""

    def _build_setup(self):
        if self.num_iterations > 1 and not self.benchmark:
            raise ValueError("num_iterations > 1 requires benchmark=True")

    @abstractmethod
    def build_setup(self) -> SetupArgs:
        """Build setup arguments."""


# The bidirectional sampler seeds NumPy's RandomState with the sample seed, which accepts only
# 0..2**32-1; out-of-range seeds used to fail only after the model had loaded.
MAX_SEED = 2**32 - 1
Seed = Annotated[int, pydantic.Field(ge=0, le=MAX_SEED)]


class SampleArgs(ArgsBase):
    """Inference sample arguments."""

    output_dir: ResolvedPath
    model: str
    extra: dict

    name: str
    num_outputs: pydantic.PositiveInt
    seed: Seed | None
    tensors_file: ResolvedFilePath | None
    pickle_file: ResolvedFilePath | None

    @pydantic.model_validator(mode="after")
    def _check_expanded_seeds(self) -> Self:
        # Each extra output uses seed + i, so the last one must stay in range too.
        if self.seed is not None and self.seed + self.num_outputs - 1 > MAX_SEED:
            raise ValueError(
                f"seed={self.seed} with num_outputs={self.num_outputs} gives per-output seeds up to "
                f"{self.seed + self.num_outputs - 1}, above the maximum {MAX_SEED}."
            )
        return self

    def get_data(self, *, device: str | int = "cpu") -> dict[str, Any]:
        import pickle

        import safetensors.torch

        data: dict[str, Any] = {}
        if self.tensors_file is not None:
            data |= safetensors.torch.load_file(self.tensors_file, device=device)
        if self.pickle_file is not None:
            with self.pickle_file.open("rb") as f:
                data |= dict(pickle.load(f))
        return data


class SampleOverrides(OverridesBase):
    """Inference sample arguments."""

    output_dir: Suppress[ResolvedPath | None] = None
    """Output directory."""
    model: str | None = None
    """Model name."""
    extra: Suppress[dict | None] = None
    """Extra arguments."""

    name: Suppress[str | None] = None
    """Name of the sample."""
    num_outputs: Training[Annotated[pydantic.PositiveInt | None, tyro.conf.arg(aliases=("-n",))]] = None
    """Number of outputs to generate per sample."""
    seed: Seed | None = None
    """Seed for the random number generator (0 to 2**32-1)."""

    tensors_file: ResolvedFilePath | None = None
    """Path to a data tensors file, e.g. a debug dump from an earlier run. Not accepted by the Ray server."""
    pickle_file: ResolvedFilePath | None = None
    """Path to a data pickle file, e.g. a debug dump from an earlier run. It is unpickled, so only use files you
    created. Not accepted by the Ray server."""

    @override
    @classmethod
    def from_files(cls, paths: list[Path], *, overrides: pydantic.BaseModel | None = None) -> list[Self]:
        objs_per_file = _from_files(cls, paths, overrides=overrides)

        # Check names
        all_objs: list[Self] = []
        names: set[str] = set()
        for path, objs in objs_per_file.items():
            for line, obj in enumerate(objs):
                if not obj.name:
                    if path.suffix.lower() == ".jsonl":
                        obj.name = f"{path.stem}_{line}"
                    else:
                        obj.name = path.stem
                if obj.name in names:
                    raise ValueError(f"Duplicate name: '{obj.name}'")
                names.add(obj.name)
                all_objs.append(obj)
        return all_objs

    def _build_sample(self):
        if self.model is None:
            self.model = ""
        if self.extra is None:
            self.extra = {}

        if self.num_outputs is None:
            self.num_outputs = 1

    @abstractmethod
    def build_sample(self, *, model_config: Any) -> SampleArgs:
        """Build sample arguments."""


def sample_output_dir(root: Path, name: str) -> Path:
    """Keep sample downloads and artifacts within the requested output root.

    ``name`` is a relative POSIX path. Nested names such as ``inference_prompt/episode`` are kept
    (published SFT validation prompts use them), but absolute paths, ``.``/``..`` and empty
    components, backslashes and NUL bytes are rejected, and the resolved directory (following any
    existing symlinks) must stay under ``root``.
    """
    if not name or "\\" in name or "\x00" in name or name.startswith("/"):
        raise ValueError(f"Sample name must be a nonempty relative path, got {name!r}.")
    if any(part in {"", ".", ".."} for part in name.split("/")):
        raise ValueError(f"Sample name must not contain empty, '.' or '..' path components, got {name!r}.")
    destination = root / name
    if not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Sample output directory for {name!r} resolves outside the requested output root.")
    return destination


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Recursively merge *overrides* into *base*, merging nested dicts instead of replacing them."""
    merged = base.copy()
    for key, value in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


_LAUNCH_DIR: contextvars.ContextVar[Path | None] = contextvars.ContextVar("_LAUNCH_DIR", default=None)


def current_launch_dir() -> Path:
    """The folder the current spec file was loaded from, or the current folder outside spec loading.

    Spec files are validated inside a chdir to their own folder; this keeps the folder the run was in
    just before that chdir available to validators that need it.
    """
    return _LAUNCH_DIR.get() or Path.cwd()


def _from_file(cls: type[_PydanticModelT], path: Path, override_data: dict[str, Any]) -> list[_PydanticModelT]:
    """Load arguments from a json/jsonl/yaml file.

    Returns a list of arguments.
    """
    # Load data from file
    if path.suffix in [".json"]:
        data_list = [json.loads(path.read_text())]
    elif path.suffix in [".jsonl"]:
        data_list = [json.loads(line) for line in path.read_text().splitlines() if line]
    elif path.suffix in [".yaml", ".yml"]:
        data_list = [yaml.safe_load(path.read_text())]
    else:
        raise ValueError(f"Unsupported file extension: {path}")

    # Validate data
    # Input paths are relative to the file path
    path = path.expanduser().absolute()
    launch_token = _LAUNCH_DIR.set(Path.cwd())
    try:
        objs = _validate_in_spec_dir(cls, path, data_list, override_data)
    finally:
        _LAUNCH_DIR.reset(launch_token)
    return objs


def _validate_in_spec_dir(
    cls: type[_PydanticModelT], path: Path, data_list: list[Any], override_data: dict[str, Any]
) -> list[_PydanticModelT]:
    with contextlib.chdir(path.parent):
        objs: list[_PydanticModelT] = []
        for i, data in enumerate(data_list):
            data = _deep_merge(data, override_data)
            try:
                objs.append(cls.model_validate(data))
            except pydantic.ValidationError as e:
                raise ValueError(
                    f"Error validating parameters from '{path}' at sample {i}\nParameters: {data}\n{e}"
                ) from e

    return objs


def _from_files(
    cls: type[_PydanticModelT], paths: list[Path], *, overrides: pydantic.BaseModel | None = None
) -> dict[Path, list[_PydanticModelT]]:
    """Load arguments from a list of json/jsonl/yaml files.

    Returns a list of arguments per file.
    """
    if not paths:
        raise ValueError("No inference parameter files")

    if overrides is None:
        override_data = {}
    else:
        override_data = overrides.model_dump(exclude_none=True)

    # Expand glob patterns
    expanded_paths: list[Path] = []
    for path in paths:
        pattern = str(path)
        if "*" in pattern:
            expanded_paths.extend(Path(g) for g in glob.glob(pattern, recursive=True))
        else:
            expanded_paths.append(path)
    paths = sorted(set(expanded_paths))

    # Load arguments from files
    objs_per_file: dict[Path, list[_PydanticModelT]] = {}
    for path in paths:
        objs_per_file[path] = _from_file(cls, path, override_data)
    return objs_per_file


def from_files(
    cls: type[_PydanticModelT], paths: list[Path], *, overrides: pydantic.BaseModel | None = None
) -> list[_PydanticModelT]:
    return list(itertools.chain.from_iterable(_from_files(cls, paths, overrides=overrides).values()))


class SampleOutput(ArgsBase):
    content: dict = pydantic.Field(default_factory=dict)
    """Output json."""
    files: list[Path] = pydantic.Field(default_factory=list)
    """List of output file paths."""

    def map_files(self, func: Callable[[Path], Path]) -> Self:
        return self.model_copy(update={"files": [func(p) for p in self.files]})


class SampleOutputs(ArgsBase):
    """Inference sample outputs."""

    args: dict
    """Sample arguments."""

    status: Literal["success", "error", "skip"] = "success"
    """Generation status. ``skip`` indicates the sample was bypassed because the loaded
    model does not support the requested modality (e.g. action/sound)."""
    message: str | None = None
    """Generation error or skip reason message."""
    stack_trace: str | None = None
    """Generation error stack trace."""

    outputs: list[SampleOutput] = pydantic.Field(default_factory=list)
    """List of sample outputs."""

    @pydantic.model_validator(mode="after")
    def _validate_name(self) -> Self:
        if "name" not in self.args:
            raise ValueError("'name' is required")
        return self

    @property
    def name(self) -> str:
        return self.args["name"]

    def map_files(self, func: Callable[[Path], Path]) -> Self:
        return self.model_copy(update={"outputs": [output.map_files(func) for output in self.outputs]})
