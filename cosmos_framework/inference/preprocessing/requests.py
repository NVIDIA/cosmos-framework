# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import contextlib
import contextvars
import glob
import itertools
import json
import os
import re
import tempfile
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
)

import omegaconf
import pydantic
import tyro
import yaml
from omegaconf import OmegaConf
from typing_extensions import Self, override
from tyro.conf import Suppress

from cosmos_framework.checkpoint.loading import CheckpointDirHf
from cosmos_framework.checkpoint.lora_overlay import LoRAOverlayConfig, LoRAWeightsSource
from cosmos_framework.configs.core.flags import TRAINING, StrEnum
from cosmos_framework.contracts.inference import InferenceConfigView
from cosmos_framework.inference.batched_cfg_policy import BatchedCfgModeField
from cosmos_framework.runtime.launch.script_init import is_rank0 as is_rank0

if TYPE_CHECKING:
    from cosmos_framework.inference.runner import Inference

if TRAINING or TYPE_CHECKING:
    T = TypeVar("T")
    Training = Annotated[T, None]
else:
    Training = Suppress


IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"]
VIDEO_EXTENSIONS = [".mp4"]
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS + VIDEO_EXTENSIONS


def _is_huggingface_url(url: str) -> bool:
    """Whether ``url`` is an https URL of huggingface.co itself, the only host that may receive the token."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host == "huggingface.co" or host.endswith(".huggingface.co"))


class _HuggingFaceTokenRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects as urllib does (a file may redirect to a CDN), without carrying the token to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and not _is_huggingface_url(newurl):
            redirected.remove_header("Authorization")
        return redirected


def _download_file_url(url: str, path: Path):
    # The request URL can come from an HTTP caller (services/ray_serve.py): match the host, not a substring.
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "http" and (parts.hostname or "").lower().endswith("huggingface.co"):
        # Hugging Face redirects http to https anyway; upgrading first lets the token travel over https only.
        url = parts._replace(scheme="https").geturl()
    if _is_huggingface_url(url):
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
    """Download from HuggingFace with token auth."""
    url = url.replace("/blob/", "/resolve/")
    headers: dict[str, str] = {}
    token = os.environ.get("HF_TOKEN")
    if not token:
        token_path = Path.home() / ".cache" / "huggingface" / "token"
        if token_path.is_file():
            token = token_path.read_text().strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_HuggingFaceTokenRedirectHandler)
    with opener.open(req) as resp, path.open("wb") as f:
        while chunk := resp.read(8192):
            f.write(chunk)


def _download_file(url: str, path: Path):
    if "://" not in url and Path(url).resolve() == path.resolve():
        return
    meta_path = Path(f"{path}.meta")
    if path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text())["url"] == url:
            return

    if "://" in url:
        # Download to a temporary directory and symlink to the final path.
        # This keeps the output directory small.
        local_path = Path(tempfile.TemporaryDirectory(delete=False).name) / path.name
        _download_file_url(url, local_path)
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


_INPUT_CACHE: contextvars.ContextVar[tuple[Path, Path, bool] | None] = contextvars.ContextVar(
    "input_cache", default=None
)


@contextlib.contextmanager
def staged_downloads(staging: Path, output_dir: Path, *, writer: bool):
    """Read matching URL inputs from the previous run. Write new inputs only under staging."""
    token = _INPUT_CACHE.set((staging, output_dir, writer))
    try:
        yield
    finally:
        _INPUT_CACHE.reset(token)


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
    cache = _INPUT_CACHE.get()
    if cache is not None:
        staging, output, writer = cache
        previous = output / download_path.relative_to(staging)
        metadata = Path(f"{previous}.meta")
        if previous.is_file() and metadata.is_file() and json.loads(metadata.read_text())["url"] == url:
            return str(previous)
        if writer:
            download_path.parent.mkdir(parents=True, exist_ok=True)
            _download_file_url(url, download_path)
            Path(f"{download_path}.meta").write_text(json.dumps({"url": url}))
    elif is_rank0():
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

    Tyro parses ``--experiment_overrides "[a=b]"`` as a single string that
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

    def load_config(self) -> InferenceConfigView:
        """Read explicit values; legacy MODULE configs and full documents compose on the framework's config store."""
        from cosmos_framework.runtime.assembly import load_inference_config_view

        return load_inference_config_view(
            self.config_file,
            self.experiment,
            overrides=_normalize_dotlist_overrides(self.experiment_overrides),
        )

    def load_model_config_dict(self) -> dict:
        """Load the resolved model values from the independent inference boundary."""
        return self.load_config()["model"]

    def load_training_config(self) -> Any:
        """Compose the TRAINING config of a MODULE config file (dataloaders included), as legacy ``load_config`` did.

        The dataset-driven callers read ``dataloader_train`` / ``dataloader_val`` from it; the inference view above
        exposes the model only. A supported legacy MODULE path composes the framework module (the shared
        translation in ``runtime.assembly.load_config``), so this consumer resolves the same canonical owners.
        """
        from cosmos_framework.runtime.assembly import load_config as load_training_config

        return load_training_config(
            self.config_file,
            self.experiment,
            overrides=_normalize_dotlist_overrides(self.experiment_overrides),
        )

    def load_model_config(self) -> omegaconf.DictConfig:
        """Load model config."""
        from cosmos_framework.inference.config.document import structure_inference_model

        return structure_inference_model(self.load_model_config_dict())


# The framework base config registers the same experiments the legacy MODULE did; the legacy path is still
# accepted and translated to this module (configs.core.legacy_identities), never imported.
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
        # A diffusers-format release (e.g. nvidia/Cosmos3-Edge) keeps its weight
        # shards in component subfolders, so the root holds only a
        # `model.safetensors.index.json` (no top-level `*.safetensors`).
        if any(path.glob("*.safetensors")) or (path / "model.safetensors.index.json").exists():
            if not (path / "config.json").exists():
                raise ValueError(f"Invalid Hugging Face checkpoint: {path}")
            return cls("hf")
        if any(path.glob("*.distcp")):
            if not (path / ".metadata").exists():
                raise ValueError(f"Invalid DCP checkpoint: {path}")
            return cls("dcp")
        raise ValueError(f"Unknown checkpoint type: {path}")


_ITERATION_DIR_PATTERN = re.compile(r"iter_\d+")
_EXPERIMENT_NAME_PATTERN = re.compile(r"[\w-]+")


def infer_experiment_from_checkpoint_path(checkpoint_path: str) -> str | None:
    """Infer the experiment name from a DCP checkpoint path.

    The experiment is the directory above the last ``iter_<N>`` directory,
    skipping an intermediate ``checkpoints`` directory:

    * ``<prefix>/<experiment>/checkpoints/iter_<N>[/...]``: training output.
    * ``<prefix>/<experiment>/iter_<N>[/...]``: iteration copied out of the training output.

    Returns ``None`` if the path matches neither layout.
    """
    parts = [part for part in checkpoint_path.split("/") if part]
    iter_indices = [i for i, part in enumerate(parts) if _ITERATION_DIR_PATTERN.fullmatch(part)]
    if not iter_indices:
        return None
    parent_parts = parts[: iter_indices[-1]]
    if parent_parts and parent_parts[-1] == "checkpoints":
        parent_parts.pop()
    if not parent_parts or not _EXPERIMENT_NAME_PATTERN.fullmatch(parent_parts[-1]):
        return None
    return parent_parts[-1]


class CheckpointConfig(pydantic.BaseModel):
    """Checkpoint config."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    model_memory_bytes: int | None = None
    """Approximate model size in bytes.

    Used for automatic sharding.
    """

    config_file: ConfigFile
    """Path to config file."""
    s3_uri: str
    """Checkpoint S3 URI."""
    hf: CheckpointDirHf
    """Config for checkpoint on Hugging Face."""

    def download(self) -> str:
        return self.hf.download()

    @property
    def pretrained_kwargs(self) -> dict[str, Any]:
        return dict(
            pretrained_model_name_or_path=self.hf.repository,
            subfolder=self.hf.subdirectory,
            revision=self.hf.revision,
        )


def _build_lora_overlay_from_fields(
    *,
    lora_checkpoint_path: str | None,
    lora_credential_path: str | None,
    lora_weights_source: LoRAWeightsSource,
    lora_rank: int | None,
    lora_alpha: float | None,
    lora_target_modules: str | None,
    lora_zero_init: bool,
) -> LoRAOverlayConfig | None:
    if not lora_checkpoint_path and not lora_zero_init:
        auxiliary_set = (
            lora_credential_path is not None
            or lora_weights_source != "auto"
            or lora_rank is not None
            or lora_alpha is not None
            or lora_target_modules is not None
        )
        if auxiliary_set:
            raise ValueError(
                "Auxiliary LoRA options (lora_credential_path / lora_weights_source / lora_rank / "
                "lora_alpha / lora_target_modules) require lora_checkpoint_path or lora_zero_init=True."
            )
        return None
    return LoRAOverlayConfig(
        checkpoint_path=lora_checkpoint_path,
        credential_path=lora_credential_path,
        weights_source=lora_weights_source,
        rank=lora_rank,
        alpha=lora_alpha,
        target_modules=lora_target_modules,
        zero_init=lora_zero_init,
    )


class CheckpointArgs(ConfigArgs):
    checkpoint_path: str

    checkpoint_type: CheckpointType
    model_memory_bytes: int | None

    checkpoint_hf: CheckpointDirHf | None

    credential_path: str
    use_ema_weights: bool
    checkpoint_cache_dir: Path | None
    # The LoRA overlay options are left out of a dump (for example setup_args.json) while they hold their defaults,
    # so the resolved setup of a run without an overlay serializes exactly as it did before these fields existed.
    lora_checkpoint_path: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    lora_credential_path: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    lora_weights_source: LoRAWeightsSource = pydantic.Field(default="auto", exclude_if=lambda value: value == "auto")
    lora_rank: int | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    lora_alpha: float | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    lora_target_modules: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    lora_zero_init: bool = pydantic.Field(default=False, exclude_if=lambda value: value is False)

    def build_lora_overlay_config(self) -> LoRAOverlayConfig | None:
        """Build a validated ``LoRAOverlayConfig`` when LoRA overlay or zero-init is requested."""
        return _build_lora_overlay_from_fields(
            lora_checkpoint_path=self.lora_checkpoint_path,
            lora_credential_path=self.lora_credential_path,
            lora_weights_source=self.lora_weights_source,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_target_modules=self.lora_target_modules,
            lora_zero_init=self.lora_zero_init,
        )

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
        lora_overlay = self.build_lora_overlay_config()
        if lora_overlay is not None:
            if self.checkpoint_type != CheckpointType.DCP or self.config_file_type != ConfigFileType.MODULE:
                raise ValueError(
                    "LoRA DCP overlay (lora_checkpoint_path / lora_zero_init) requires a DCP training "
                    "checkpoint with a MODULE recipe config_file."
                )
            if self.checkpoint_cache_dir is not None:
                raise ValueError(
                    "checkpoint_cache_dir is not supported with LoRA DCP overlay "
                    "(lora_checkpoint_path / lora_zero_init)."
                )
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

    credential_path: Training[str] = "credentials/<credential>.secret"
    """Path to S3 credentials file for remote checkpoint loading."""
    use_ema_weights: Training[bool] = True
    """If True, use EMA weights. Otherwise, use regular weights."""
    checkpoint_cache_dir: Training[Path | None] = None
    """Directory for caching S3 checkpoints."""
    lora_checkpoint_path: Training[str | None] = None
    """Optional trainable-only LoRA DCP checkpoint directory (local or s3://) overlaid onto checkpoint_path."""
    lora_credential_path: Training[str | None] = None
    """Optional S3 credentials file for lora_checkpoint_path (defaults to credential_path)."""
    lora_weights_source: Training[LoRAWeightsSource] = "auto"
    """Namespace to load from lora_checkpoint_path: 'auto' (follows base EMA preference), 'net', or 'net_ema'."""
    lora_rank: Training[int | None] = None
    """Optional LoRA rank override (defaults to the experiment / pipeline config value)."""
    lora_alpha: Training[float | None] = None
    """Optional LoRA alpha override (defaults to the experiment / pipeline config value)."""
    lora_target_modules: Training[str | None] = None
    """Optional comma-separated LoRA target modules override."""
    lora_zero_init: Training[bool] = False
    """Inject zero-initialized LoRA adapters (lora_B = 0) without loading an adapter checkpoint; the adapters then add
    nothing to the base model."""

    def build_lora_overlay_config(self) -> LoRAOverlayConfig | None:
        """Build a validated ``LoRAOverlayConfig`` when LoRA overlay or zero-init is requested."""
        return _build_lora_overlay_from_fields(
            lora_checkpoint_path=self.lora_checkpoint_path,
            lora_credential_path=self.lora_credential_path,
            lora_weights_source=self.lora_weights_source,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_target_modules=self.lora_target_modules,
            lora_zero_init=self.lora_zero_init,
        )

    def _build_checkpoint(self, checkpoints: dict[str, CheckpointConfig]):
        # Detect checkpoint type
        if self.checkpoint_path in checkpoints:
            self.checkpoint_type = CheckpointType.HF
            checkpoint = checkpoints[self.checkpoint_path]
            self.model_memory_bytes = checkpoint.model_memory_bytes
            self.config_file = checkpoint.config_file
            self.checkpoint_hf = checkpoint.hf
        elif self.checkpoint_path.startswith(("s3://", "http://", "https://")):
            self.checkpoint_type = CheckpointType.DCP
            self.checkpoint_path = self.checkpoint_path.rstrip("/")
            # Strip '/model' suffix, since it isn't included in checkpoint_db.
            # Automatically added during checkpoint load by
            # 'projects.cosmos3.cosmos3.utils.model_loader.load_model_from_checkpoint'.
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
        self.config_file_type = ConfigFileType.from_path(self.config_file)

        if self.checkpoint_type == CheckpointType.DCP and self.config_file_type == ConfigFileType.MODULE:
            # Infer missing values from checkpoint path
            if not self.experiment:
                experiment = infer_experiment_from_checkpoint_path(self.checkpoint_path)
                if experiment is None:
                    raise ValueError(
                        f"Could not infer experiment from checkpoint path: {self.checkpoint_path}. "
                        "Expected '<experiment>/checkpoints/iter_<N>' or '<experiment>/iter_<N>' in the path; "
                        "otherwise, pass '--experiment' explicitly."
                    )
                self.experiment = experiment

        experiment_overrides = [
            f"checkpoint.load_from_object_store.enabled={self.checkpoint_path.startswith('s3://')}",
            # Pretrained weights are only needed for training.
            # See 'projects.cosmos3.cosmos3.configs.base.config.Config._set_skip_pretrained_if_checkpoint_exists()'.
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
    ep_size: pydantic.PositiveInt = 1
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
    use_taehv_super_decoder: bool

    @pydantic.model_validator(mode="after")
    def _validate_expert_parallelism(self) -> Self:
        # Every check below holds trivially without EP; returning early leaves non-EP validation unchanged.
        if self.ep_size == 1:
            return self
        # EP groups are contiguous ranks and CP is the innermost overlay axis, so ``cp_size % ep_size == 0`` keeps
        # each EP group inside one CFG branch of one replica. The two CFG branches may run different MoE calls
        # (a warm text-KV cache skips the understanding MoE on one branch only), so a group spanning them could
        # hang its expert collectives.
        if self.cp_size % self.ep_size:
            raise ValueError(
                "ep_size must divide cp_size; EP collectives cannot cross CFG branches or inference replicas."
            )
        if self.world_size % self.ep_size:
            raise ValueError("ep_size must divide the inference world size.")
        if self.ep_size > 1 and self.dp_shard_size > 1 and self.world_size > self.cp_size * self.cfgp_size:
            raise ValueError(
                "EP with FSDP requires a single inference replica (cp_size * cfgp_size == world_size); "
                "expert FSDP collectives cannot cross independent inference replicas."
            )
        return self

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
    ep_size: pydantic.PositiveInt = 1
    """Expert parallel degree; must divide cp_size, so each EP group stays inside one CFG branch of one replica.

    EP with FSDP currently requires a single inference replica across the whole world.
    """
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
    """Whether to AOT-compile the Wan VAE encoder's chunks for the default sample resolution at startup."""
    use_vae_decode_compile: bool = False
    """Whether to statically compile steady-state Wan VAE decoder slices."""
    use_taehv_super_decoder: bool = False
    """Whether to replace the Wan 2.2 decoder with the TAEHV Super decoder."""

    def _build_parallelism(self, world_size: int | None, local_world_size: int | None, device_memory_bytes: int | None):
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
    strict_guardrail_errors: bool = pydantic.Field(default=False, exclude_if=lambda value: value is False)
    """Expose guardrail runtime failures and suppress prompt-bearing diagnostics for strict evaluation."""


class GuardrailOverrides(OverridesBase):
    guardrails: bool = False
    """Enable guardrails."""
    offload_guardrail_models: bool = False
    """Offload guardrail models to CPU."""
    strict_guardrail_errors: bool = pydantic.Field(default=False, exclude_if=lambda value: value is False)
    """Enable strict guardrail error accounting for evaluation."""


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
    use_batched_cfg: BatchedCfgModeField
    diffusion_cache: bool
    diffusion_cache_thresh: float | None
    diffusion_cache_residual_order: int | None
    diffusion_cache_max_consecutive_cached: pydantic.NonNegativeInt | None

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
    """If True, catch and log errors instead of raising them."""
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
    use_batched_cfg: BatchedCfgModeField = "auto"
    """Run conditional and unconditional CFG branches as a single batched forward of
    size 2N instead of two sequential N-forwards. This does not reduce CFG FLOPs, so
    it only helps while one GPU still has headroom for the larger forward; long or
    high-resolution workloads can already saturate it, and batching also increases
    peak activation memory.

    ``auto`` (the default) batches when one GPU's share of the batch's generated
    tokens is at most 5,000 per forward (context parallelism divides the count by
    ``cp_size``), and never when guidance is 1.0. That ceiling was measured on H100
    SXM (80GB HBM3) and GB200 only, so ``auto`` stays off on any other GPU, including
    H100 PCIe/NVL; see ``inference.batched_cfg_policy``. ``on`` forces batching
    wherever it is legal and ``off`` always runs the two branches sequentially. Any
    setting is overridden when cfg-parallel (``cfgp_size > 1``) is selected, which
    takes precedence."""
    diffusion_cache: bool = False
    """Enable the diffusion-time inference cache.
    Shared inference setup disables the cache by default. The inference CLI enables
    it by default; pass ``--no-diffusion-cache`` to disable it. Caching is based on
    SeaCache: Spectral-Evolution-Aware Cache for Accelerating Diffusion Models
    (https://arxiv.org/abs/2602.18993). Autoregressive and KV-cache generation
    bypass the cache automatically.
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

    def _build_setup(self):
        if self.num_iterations > 1 and not self.benchmark:
            raise ValueError("num_iterations > 1 requires benchmark=True")

    @abstractmethod
    def build_setup(self) -> SetupArgs:
        """Build setup arguments."""


# NumPy's RandomState, used by the bidirectional sampler, requires an unsigned 32-bit seed.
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
    """Random seed in [0, 2**32 - 1]. Each additional output increments the seed by one."""

    tensors_file: ResolvedFilePath | None = None
    """Path to data tensors file."""
    pickle_file: ResolvedFilePath | None = None
    """Path to data pickle file."""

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


def sample_output_dir(root: Path, name: str, *, allow_nested: bool = False) -> Path:
    """Keep sample downloads and artifacts within the requested output root."""
    parts = name.split("/")
    if (not allow_nested and len(parts) != 1) or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Sample name has an invalid path component: {name!r}.")
    if "\\" in name or "\x00" in name:
        raise ValueError(f"Sample name contains an invalid character: {name!r}.")
    destination = root / name
    if not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Sample output directory resolves outside the requested output root.")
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

            if "pickle_file" in data:
                pickle_file = data["pickle_file"]

                if isinstance(pickle_file, str) and pickle_file.startswith(("http://", "https://")):
                    local_path = Path.home() / ".cache" / "cosmos3" / Path(pickle_file).name
                    local_path.parent.mkdir(parents=True, exist_ok=True)

                    if not local_path.exists():
                        _download_file_url(pickle_file, local_path)

                    data["pickle_file"] = local_path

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
    guardrail_rejection: Literal["text_guardrail", "video_guardrail"] | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Explicit policy rejection, distinct from technical guardrail or generation failures."""

    resume_key: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """Fingerprint of the generation setup used for file-based resume."""

    outputs: list[SampleOutput] = pydantic.Field(default_factory=list)
    """List of sample outputs."""

    @pydantic.model_validator(mode="after")
    def _validate_name(self) -> Self:
        if "name" not in self.args:
            raise ValueError("'name' is required")
        if self.guardrail_rejection is not None and self.status != "error":
            raise ValueError("A guardrail policy rejection requires error status")
        return self

    @property
    def name(self) -> str:
        return self.args["name"]

    def map_files(self, func: Callable[[Path], Path]) -> Self:
        return self.model_copy(update={"outputs": [output.map_files(func) for output in self.outputs]})


def write_sample_result(directory: Path, result: SampleOutputs, resume_key: str | None) -> None:
    """Atomically publish the same receipt for every inference route."""
    result.resume_key = resume_key
    receipt = directory / "sample_outputs.json"
    temp = receipt.with_suffix(".json.tmp")
    temp.write_text(result.model_dump_json())
    temp.replace(receipt)
