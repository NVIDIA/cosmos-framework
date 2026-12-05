# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Resolve Cosmos3 checkpoint sources and validate Reasoner/DFlash layouts."""

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from .profile_contract import MODEL_VARIANT_BY_SHAPE, PRECISION_BY_QUANTIZATION

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class ModelSource(NamedTuple):
    original_value: str
    repo_id: str | None = None
    revision: str = "main"


class CheckpointInfo(NamedTuple):
    model_variant: str
    precision: str


def parse_model_source(
    source_value: str | None,
    *,
    env_var_name: str = "COSMOS3_MODEL__MODEL_PATH",
    allow_huggingface: bool = True,
) -> ModelSource | None:
    """Parse a model source, optionally restricting it to a local path."""

    normalized_source = (source_value or "").strip()
    if not normalized_source:
        return None
    if normalized_source.startswith("hf://"):
        if not allow_huggingface:
            raise ValueError(
                f"{env_var_name} must be an absolute local path; "
                "Hugging Face sources are not supported"
            )
        parsed = urlsplit(normalized_source)
        if parsed.query or parsed.fragment or "@" in parsed.netloc:
            raise ValueError(
                f"{env_var_name} Hugging Face URI must not contain credentials, "
                "query, or fragment"
            )
        repository_reference = f"{parsed.netloc}{parsed.path}"
        repo_id, revision_separator, revision = repository_reference.partition(":")
        if not _HF_REPO_RE.fullmatch(repo_id):
            raise ValueError(
                f"{env_var_name} must use hf://owner/repository[:revision]"
            )
        if revision_separator and not revision:
            raise ValueError(
                f"{env_var_name} Hugging Face revision cannot be empty"
            )
        if revision.startswith("/") or ".." in PurePosixPath(revision).parts:
            raise ValueError(f"{env_var_name} Hugging Face revision is unsafe")
        return ModelSource(
            original_value=normalized_source,
            repo_id=repo_id,
            revision=revision or "main",
        )

    local_path = Path(normalized_source)
    if not local_path.is_absolute():
        expected_source = "an absolute local path"
        if allow_huggingface:
            expected_source += " or hf://owner/repository[:revision]"
        raise ValueError(f"{env_var_name} must be {expected_source}")
    if local_path.resolve() == Path("/"):
        raise ValueError(f"{env_var_name} cannot be the filesystem root")
    return ModelSource(original_value=normalized_source)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def inspect_checkpoint_config(config: dict[str, Any]) -> CheckpointInfo:
    """Infer the Reasoner model variant and precision."""

    architectures = {
        str(value) for value in config.get("architectures", []) if value is not None
    }
    model_type = str(config.get("model_type", "")).lower()
    is_omni = (
        "Cosmos3ForConditionalGeneration" in architectures
        or model_type == "cosmos3_omni"
    )
    is_reasoner = (
        (
            "Qwen3VLForConditionalGeneration" in architectures
            and model_type == "qwen3_vl"
        )
        or (
            "Cosmos3EdgeForConditionalGeneration" in architectures
            and model_type == "cosmos3_edge"
        )
    )
    if not (is_omni or is_reasoner):
        raise ValueError(
            "COSMOS3_MODEL__MODEL_PATH is not a supported Cosmos3 Reasoner or "
            "Cosmos3 Omni checkpoint"
        )

    text_config = _as_dict(config.get("text_config")) or config
    if (
        model_type == "cosmos3_edge"
        and "Cosmos3EdgeForConditionalGeneration" in architectures
    ):
        n_routed_experts = text_config.get("n_routed_experts")
        if n_routed_experts is not None and (
            type(n_routed_experts) is not int or n_routed_experts != 0
        ):
            raise ValueError(
                "Cosmos3 Edge checkpoint must be dense "
                "(n_routed_experts=0 or null)"
            )
    shape = (
        text_config.get("hidden_size"),
        text_config.get("num_hidden_layers"),
    )
    model_variant = MODEL_VARIANT_BY_SHAPE.get(shape)
    if model_variant is None:
        raise ValueError(
            "Unsupported Cosmos3 Reasoner shape "
            f"hidden_size={shape[0]}, num_hidden_layers={shape[1]}"
        )

    quantization = _as_dict(config.get("quantization_config")) or _as_dict(
        text_config.get("quantization_config")
    )
    if quantization:
        algorithm = str(
            quantization.get("quant_algo")
            or quantization.get("quant_method")
            or quantization.get("algorithm")
            or ""
        ).upper()
        precision = PRECISION_BY_QUANTIZATION.get(algorithm)
        if precision is None:
            raise ValueError(
                f"Unsupported Cosmos3 Reasoner quantization algorithm {algorithm!r}"
            )
    else:
        dtype = str(
            text_config.get("torch_dtype")
            or config.get("torch_dtype")
            or text_config.get("dtype")
            or config.get("dtype")
            or "bfloat16"
        ).lower()
        if dtype not in {"bf16", "bfloat16", "torch.bfloat16"}:
            raise ValueError(
                f"Unsupported unquantized Cosmos3 Reasoner dtype {dtype!r}; "
                "expected bfloat16"
            )
        precision = "bf16"

    return CheckpointInfo(
        model_variant=model_variant,
        precision=precision,
    )


def _read_json(
    path: Path,
    *,
    checkpoint_name: str = "Reasoner",
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{checkpoint_name} checkpoint is missing {path}"
        ) from None
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{checkpoint_name} checkpoint contains invalid JSON: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(
            f"{checkpoint_name} checkpoint JSON must be an object: {path}"
        )
    return value


def validate_checkpoint_directory(path: Path) -> CheckpointInfo:
    """Validate the minimum files vLLM needs and return inferred checkpoint data."""

    if not path.is_dir():
        raise FileNotFoundError(f"COSMOS3_MODEL__MODEL_PATH directory does not exist: {path}")
    config = dict(_read_json(path / "config.json"))
    # ModelOpt serving exports can store quantization metadata exclusively in
    # this sidecar, which vLLM also reads when loading the checkpoint.
    quantization_path = path / "hf_quant_config.json"
    if quantization_path.is_file() and not (
        config.get("quantization_config")
        or _as_dict(config.get("text_config")).get("quantization_config")
    ):
        config["quantization_config"] = _read_json(quantization_path)
    info = inspect_checkpoint_config(config)

    indices = sorted(path.glob("*.safetensors.index.json"))
    if indices:
        for index in indices:
            weight_map = _read_json(index).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Checkpoint index has no weight_map: {index}")
            for filename in weight_map.values():
                relative = PurePosixPath(str(filename))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"Unsafe weight path in checkpoint index: {filename!r}"
                    )
                weight_path = path.joinpath(*relative.parts)
                if not weight_path.is_file():
                    raise FileNotFoundError(
                        f"Reasoner checkpoint is missing indexed weight file: "
                        f"{weight_path}"
                    )
    elif not any(path.glob("*.safetensors")) and not any(
        path.glob("transformer/*.safetensors")
    ):
        raise FileNotFoundError(
            f"Reasoner checkpoint has no safetensors weights or weight index: {path}"
        )

    tokenizer_candidates = (
        path / "tokenizer.json",
        path / "text_tokenizer" / "tokenizer.json",
        path / "tokenizer_config.json",
    )
    if not any(candidate.is_file() for candidate in tokenizer_candidates):
        raise FileNotFoundError(
            f"Reasoner checkpoint has no tokenizer files under {path}"
        )
    if not any(
        (path / filename).is_file()
        for filename in (
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        )
    ):
        raise FileNotFoundError(
            f"Reasoner checkpoint has no processor configuration under {path}"
        )
    return info


def validate_dflash_checkpoint_directory(path: Path) -> None:
    """Validate the intentionally minimal DFlash checkpoint layout."""

    if not path.is_dir():
        raise FileNotFoundError(
            f"COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH directory does not exist: {path}"
        )
    _read_json(path / "config.json", checkpoint_name="DFlash")
    weights_path = path / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"DFlash checkpoint is missing {weights_path}")


def materialize_model_source(
    model_source: ModelSource,
    *,
    cache_dir: Path,
    hf_token: str | None,
    download_disabled: bool,
) -> Path:
    """Resolve a local or Hugging Face source to a local checkpoint directory."""

    if model_source.repo_id is None:
        return Path(model_source.original_value)

    if download_disabled:
        raise ValueError(
            "COSMOS3_DISABLE_MODEL_DOWNLOAD cannot be enabled with a Hugging Face "
            "COSMOS3_MODEL__MODEL_PATH because resolving hf:// requires a model download; "
            "use an absolute local COSMOS3_MODEL__MODEL_PATH instead"
        )
    from huggingface_hub import constants, snapshot_download

    # Override the library's cached offline setting for this download.
    constants.HF_HUB_OFFLINE = False
    return Path(
        snapshot_download(
            repo_id=model_source.repo_id,
            revision=model_source.revision,
            cache_dir=str(cache_dir),
            token=hf_token,
            local_files_only=False,
        )
    )
