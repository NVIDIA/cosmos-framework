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

"""UniAE Encoder pretrained-weight restoration from a supplied vision module (RF-021 U3 checkpoint owner).

Whole bodies of the source ``Encoder._initialize_weights``/``_initialize_head_weights``: they read the
supplied module ``state_dict()``, remap HuggingFace SigLIP2 keys and ``.data.copy_`` into the same
Encoder receiver. Dedicated leaf beside the shared ``checkpoint/tokenizer.py``.

It also holds the UniAE checkpoint identity helpers (RF-024T, OWNERSHIP_MAP M-5.5): resolve stable identities for
local and S3 tokenizer checkpoints.
"""

import hashlib  # noqa: I001 - preserve source import order and exact release-fence boundaries
import json

import os

from collections.abc import (
    Mapping,
    Sequence,
)

from numbers import Real

from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import boto3
import torch
import torch.nn as nn
from loguru import logger as logging

from cosmos_framework.checkpoint.uniae.checkpoint_io import (
    DCP_MODEL_LOAD_INFO_KEY,
    DCPModelLoadInfo,
    load_dcp_model_checkpoint,
    load_torch_checkpoint,
)
from cosmos_framework.parallelism.context import broadcast_object, get_rank
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log


# Preserve the original method docstring literals during relocation.
# fmt: off
def initialize_uniae_encoder_weights(self, pretrained_model: nn.Module) -> None:
    """Initialize weights from pretrained vision model.

        Args:
            pretrained_model: Pretrained vision model (e.g., SigLIP2).
        """
    pretrained_weight = pretrained_model.state_dict()

    # Copy patch embedding weights
    if "embeddings.patch_embedding.weight" in pretrained_weight:
        s1 = pretrained_weight["embeddings.patch_embedding.weight"].shape[1]
        self.input_layer.weight.data[:, :s1].copy_(pretrained_weight["embeddings.patch_embedding.weight"])
        if hasattr(self.input_layer, "bias") and self.input_layer.bias is not None:
            self.input_layer.bias.data.copy_(pretrained_weight["embeddings.patch_embedding.bias"])

    # Copy position embedding
    if (
        "embeddings.position_embedding.weight" in pretrained_weight
        and getattr(self, "pos_embedder", None) is not None
    ):
        self.pos_embedder.position_embedding.weight.data.copy_(
            pretrained_weight["embeddings.position_embedding.weight"]
        )

    # Copy transformer block weights
    for block_idx, block in enumerate(self.blocks):
        prefix = f"encoder.layers.{block_idx}"

        # Layer norms
        if f"{prefix}.layer_norm1.weight" in pretrained_weight:
            block.norm1.weight.data.copy_(pretrained_weight[f"{prefix}.layer_norm1.weight"])
        if f"{prefix}.layer_norm1.bias" in pretrained_weight:
            block.norm1.bias.data.copy_(pretrained_weight[f"{prefix}.layer_norm1.bias"])
        if f"{prefix}.layer_norm2.weight" in pretrained_weight:
            block.norm2.weight.data.copy_(pretrained_weight[f"{prefix}.layer_norm2.weight"])
        if f"{prefix}.layer_norm2.bias" in pretrained_weight:
            block.norm2.bias.data.copy_(pretrained_weight[f"{prefix}.layer_norm2.bias"])

        # Attention QKV
        if hasattr(block.attn, "to_qkv"):
            q_weight = pretrained_weight.get(f"{prefix}.self_attn.q_proj.weight")
            k_weight = pretrained_weight.get(f"{prefix}.self_attn.k_proj.weight")
            v_weight = pretrained_weight.get(f"{prefix}.self_attn.v_proj.weight")

            if q_weight is not None and k_weight is not None and v_weight is not None:
                qkv_weight = torch.cat([q_weight, k_weight, v_weight], dim=0)
                block.attn.to_qkv.weight.data.copy_(qkv_weight)

            q_bias = pretrained_weight.get(f"{prefix}.self_attn.q_proj.bias")
            k_bias = pretrained_weight.get(f"{prefix}.self_attn.k_proj.bias")
            v_bias = pretrained_weight.get(f"{prefix}.self_attn.v_proj.bias")

            if q_bias is not None and k_bias is not None and v_bias is not None:
                qkv_bias = torch.cat([q_bias, k_bias, v_bias], dim=0)
                block.attn.to_qkv.bias.data.copy_(qkv_bias)

        # Attention output projection
        if hasattr(block.attn, "to_out"):
            if f"{prefix}.self_attn.out_proj.weight" in pretrained_weight:
                block.attn.to_out.weight.data.copy_(pretrained_weight[f"{prefix}.self_attn.out_proj.weight"])
            if f"{prefix}.self_attn.out_proj.bias" in pretrained_weight:
                block.attn.to_out.bias.data.copy_(pretrained_weight[f"{prefix}.self_attn.out_proj.bias"])

        # MLP weights
        if hasattr(block.mlp, "mlp") and len(block.mlp.mlp) > 2:
            if f"{prefix}.mlp.fc1.weight" in pretrained_weight:
                block.mlp.mlp[0].weight.data.copy_(pretrained_weight[f"{prefix}.mlp.fc1.weight"])
            if f"{prefix}.mlp.fc1.bias" in pretrained_weight:
                block.mlp.mlp[0].bias.data.copy_(pretrained_weight[f"{prefix}.mlp.fc1.bias"])
            if f"{prefix}.mlp.fc2.weight" in pretrained_weight:
                block.mlp.mlp[2].weight.data.copy_(pretrained_weight[f"{prefix}.mlp.fc2.weight"])
            if f"{prefix}.mlp.fc2.bias" in pretrained_weight:
                block.mlp.mlp[2].bias.data.copy_(pretrained_weight[f"{prefix}.mlp.fc2.bias"])

    # Post layer norm
    if hasattr(self, "post_layernorm"):
        if "post_layernorm.weight" in pretrained_weight:
            self.post_layernorm.weight.data.copy_(pretrained_weight["post_layernorm.weight"])
        if "post_layernorm.bias" in pretrained_weight:
            self.post_layernorm.bias.data.copy_(pretrained_weight["post_layernorm.bias"])

    # Head weights
    if hasattr(self, "head"):
        self._initialize_head_weights(pretrained_weight)

    logging.info("Successfully initialized encoder weights from pretrained model")


def initialize_uniae_encoder_head_weights(self, pretrained_weight: dict[str, torch.Tensor]) -> None:
    """Initialize pooling head weights from pretrained model.

        Args:
            pretrained_weight: State dict from pretrained model.
        """
    head_prefix = "head"

    if f"{head_prefix}.probe" in pretrained_weight:
        probe_weight = pretrained_weight[f"{head_prefix}.probe"].squeeze()
        self.head.probe.data.copy_(probe_weight)

    # Cross-attention weights
    if hasattr(self.head.attention, "to_q") and hasattr(self.head.attention, "to_kv"):
        if f"{head_prefix}.attention.in_proj_weight" in pretrained_weight:
            in_proj_weight = pretrained_weight[f"{head_prefix}.attention.in_proj_weight"]
            q_weight, k_weight, v_weight = in_proj_weight.chunk(3, dim=0)
            self.head.attention.to_q.weight.data.copy_(q_weight)
            kv_weight = torch.cat([k_weight, v_weight], dim=0)
            self.head.attention.to_kv.weight.data.copy_(kv_weight)

        if f"{head_prefix}.attention.in_proj_bias" in pretrained_weight:
            in_proj_bias = pretrained_weight[f"{head_prefix}.attention.in_proj_bias"]
            q_bias, k_bias, v_bias = in_proj_bias.chunk(3, dim=0)
            self.head.attention.to_q.bias.data.copy_(q_bias)
            kv_bias = torch.cat([k_bias, v_bias], dim=0)
            self.head.attention.to_kv.bias.data.copy_(kv_bias)

    # Attention output projection
    if f"{head_prefix}.attention.out_proj.weight" in pretrained_weight:
        self.head.attention.to_out.weight.data.copy_(pretrained_weight[f"{head_prefix}.attention.out_proj.weight"])
    if f"{head_prefix}.attention.out_proj.bias" in pretrained_weight:
        self.head.attention.to_out.bias.data.copy_(pretrained_weight[f"{head_prefix}.attention.out_proj.bias"])

    # Head layer norm
    if f"{head_prefix}.layernorm.weight" in pretrained_weight:
        self.head.layernorm.weight.data.copy_(pretrained_weight[f"{head_prefix}.layernorm.weight"])
    if f"{head_prefix}.layernorm.bias" in pretrained_weight:
        self.head.layernorm.bias.data.copy_(pretrained_weight[f"{head_prefix}.layernorm.bias"])

    # Head MLP
    if hasattr(self.head.mlp, "mlp") and len(self.head.mlp.mlp) > 2:
        if f"{head_prefix}.mlp.fc1.weight" in pretrained_weight:
            self.head.mlp.mlp[0].weight.data.copy_(pretrained_weight[f"{head_prefix}.mlp.fc1.weight"])
        if f"{head_prefix}.mlp.fc1.bias" in pretrained_weight:
            self.head.mlp.mlp[0].bias.data.copy_(pretrained_weight[f"{head_prefix}.mlp.fc1.bias"])
        if f"{head_prefix}.mlp.fc2.weight" in pretrained_weight:
            self.head.mlp.mlp[2].weight.data.copy_(pretrained_weight[f"{head_prefix}.mlp.fc2.weight"])
        if f"{head_prefix}.mlp.fc2.bias" in pretrained_weight:
            self.head.mlp.mlp[2].bias.data.copy_(pretrained_weight[f"{head_prefix}.mlp.fc2.bias"])
# fmt: on


_S3_CHECKPOINT_OBJECT_SUFFIXES = frozenset({".ckpt", ".pt", ".pth", ".safetensors"})
_S3_NOT_FOUND_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


def extract_checkpoint_provenance(
    payload: Mapping[str, object],
    *,
    source: str,
) -> tuple[str | None, dict[str, object] | None]:
    """Extract normalized checkpoint provenance from a latent-statistics payload."""
    signature = payload.get("signature")
    source_checkpoint = payload.get("source_checkpoint")
    source_checkpoint_identity = payload.get("source_checkpoint_identity")
    if isinstance(signature, Mapping):
        if source_checkpoint is None:
            source_checkpoint = signature.get("vae_path")
        if source_checkpoint_identity is None:
            source_checkpoint_identity = signature.get("vae_identity")
    if source_checkpoint is not None and not isinstance(source_checkpoint, str):
        raise ValueError(
            f"Latent-normalization source_checkpoint in {source} must be a string, "
            f"got {type(source_checkpoint).__name__}."
        )
    if source_checkpoint_identity is not None and not isinstance(source_checkpoint_identity, Mapping):
        raise ValueError(
            f"Latent-normalization source_checkpoint_identity in {source} must be a mapping, "
            f"got {type(source_checkpoint_identity).__name__}."
        )
    normalized_checkpoint_identity = (
        dict(source_checkpoint_identity) if isinstance(source_checkpoint_identity, Mapping) else None
    )
    return source_checkpoint, normalized_checkpoint_identity


def stable_object_metadata(response: dict[str, object]) -> dict[str, object]:
    """Extract stable identity fields from an S3 response."""
    last_modified = response.get("LastModified")
    return {
        "etag": str(response.get("ETag", "")).strip('"'),
        "version_id": response.get("VersionId"),
        "content_length": response.get("ContentLength", response.get("Size")),
        "last_modified": last_modified.isoformat() if hasattr(last_modified, "isoformat") else str(last_modified),
    }


def make_s3_client(credentials_path: str | None) -> Any:
    """Construct an S3 client from the repository credential-file format."""
    if credentials_path is None:
        return boto3.client("s3")
    with open(credentials_path) as credential_file:
        credentials = json.load(credential_file)
    return boto3.client(
        "s3",
        aws_access_key_id=credentials.get("aws_access_key_id"),
        aws_secret_access_key=credentials.get("aws_secret_access_key"),
        endpoint_url=credentials.get("endpoint_url"),
        region_name=credentials.get("region_name", "us-east-1"),
    )


def _sha256_file(path: Path) -> str:
    """Hash one local file without loading it fully into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as checkpoint_file:
        while chunk := checkpoint_file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _head_s3_object(client: Any, *, bucket: str, key: str) -> dict[str, object] | None:
    """Return exact-object metadata, or ``None`` when the key does not exist."""
    try:
        response = client.head_object(Bucket=bucket, Key=key)
    except Exception as exc:
        error = getattr(exc, "response", {}).get("Error", {})
        if str(error.get("Code", "")) in _S3_NOT_FOUND_CODES:
            return None
        raise
    if not isinstance(response, dict):
        raise TypeError(f"S3 HEAD for s3://{bucket}/{key} returned {type(response).__name__}, expected dict.")
    return response


def _list_s3_prefix_objects(client: Any, *, bucket: str, prefix: str) -> list[dict[str, object]]:
    """Return stable identities for checkpoint children, excluding a folder marker."""
    objects: list[dict[str, object]] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            if item["Key"] == prefix:
                continue
            objects.append(
                {
                    "key": item["Key"],
                    **stable_object_metadata(item),
                }
            )
    objects.sort(key=lambda item: str(item["key"]))
    return objects


def resolve_checkpoint_identity(checkpoint_path: str, credentials_path: str | None) -> dict[str, object]:
    """Resolve a stable model identity for local files/directories or S3 objects."""
    parsed = urlparse(checkpoint_path)
    if parsed.scheme == "s3":
        client = make_s3_client(credentials_path)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        object_suffix = PurePosixPath(key).suffix.lower()
        if not key.endswith("/") and object_suffix in _S3_CHECKPOINT_OBJECT_SUFFIXES:
            response = _head_s3_object(client, bucket=bucket, key=key)
            if response is None:
                raise FileNotFoundError(f"Checkpoint object does not exist: {checkpoint_path}")
            return {
                "kind": "s3_object",
                "bucket": bucket,
                "key": key,
                **stable_object_metadata(response),
            }

        prefix = key.rstrip("/") + "/"
        objects = _list_s3_prefix_objects(client, bucket=bucket, prefix=prefix)
        exact_response = None if key.endswith("/") else _head_s3_object(client, bucket=bucket, key=key)
        if objects:
            if exact_response is not None:
                raise ValueError(
                    f"Ambiguous S3 checkpoint path {checkpoint_path}: an exact non-checkpoint object and "
                    "checkpoint children both exist."
                )
            return {"kind": "s3_prefix", "bucket": bucket, "prefix": prefix, "objects": objects}
        if exact_response is not None:
            raise ValueError(
                f"S3 checkpoint object {checkpoint_path} has unsupported suffix {object_suffix!r}; "
                f"expected one of {sorted(_S3_CHECKPOINT_OBJECT_SUFFIXES)} or a DCP prefix."
            )
        raise FileNotFoundError(f"Checkpoint object or prefix does not exist: {checkpoint_path}")

    path = Path(checkpoint_path)
    if path.is_file():
        return {
            "kind": "local_file",
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    if path.is_dir():
        files = [candidate for candidate in sorted(path.rglob("*")) if candidate.is_file()]
        return {
            "kind": "local_directory",
            "path": str(path.resolve()),
            "files": [
                {
                    "path": str(candidate.relative_to(path)),
                    "size": candidate.stat().st_size,
                    "sha256": _sha256_file(candidate),
                }
                for candidate in files
            ],
        }
    raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")


_IGNORED_LEGACY_CHECKPOINT_PREFIXES = (
    "ema.",
    "loss_fn.",
    "text_decoder_wrapper.",
    "tokenizer.",
)
_LEGACY_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt")


def _is_legacy_checkpoint_file(checkpoint_path: str) -> bool:
    """Distinguish torch checkpoint files from DCP component directories."""
    is_remote = checkpoint_path.startswith("s3://")
    if not is_remote and os.path.isdir(checkpoint_path):
        return False
    return checkpoint_path.lower().endswith(_LEGACY_CHECKPOINT_SUFFIXES) or (
        not is_remote and os.path.isfile(checkpoint_path)
    )


def _derive_legacy_latent_norm_path(checkpoint_path: str) -> str:
    """Derive the latent-stat sidecar for a legacy checkpoint file."""
    checkpoint_stem, checkpoint_suffix = os.path.splitext(checkpoint_path)
    if checkpoint_suffix.lower() in _LEGACY_CHECKPOINT_SUFFIXES:
        return checkpoint_stem + "_latent_norm.pt"
    return checkpoint_path + "_latent_norm.pt"


def _coerce_latent_norm_vector(
    values: object,
    *,
    field_name: str,
    z_dim: int,
    source: str,
    strictly_positive: bool = False,
) -> torch.Tensor:
    """Convert one tensor/JSON vector to validated CPU float64 statistics."""
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool:
            raise ValueError(f"Latent-normalization {field_name} in {source} must contain real numbers, not booleans.")
        if values.is_complex():
            raise ValueError(
                f"Latent-normalization {field_name} in {source} must contain real numbers, not complex values."
            )
        vector = values.detach().to(device="cpu", dtype=torch.float64)  # [C_candidate]
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
            raise ValueError(f"Latent-normalization {field_name} in {source} must contain only real numbers.")
        vector = torch.tensor(list(values), dtype=torch.float64)  # [C_candidate]
    else:
        raise TypeError(
            f"Latent-normalization {field_name} in {source} must be a tensor or numeric sequence, "
            f"got {type(values).__name__}."
        )

    if vector.ndim != 1 or vector.shape[0] != z_dim:
        raise ValueError(
            f"Latent-normalization {field_name} in {source} must have shape ({z_dim},), got {tuple(vector.shape)}."
        )
    finite_mask = torch.isfinite(vector)  # [C]
    if not bool(finite_mask.all().item()):
        raise ValueError(f"Latent-normalization {field_name} in {source} contains non-finite values.")
    if strictly_positive:
        positive_mask = vector > 0  # [C]
        if not bool(positive_mask.all().item()):
            raise ValueError(f"Latent-normalization {field_name} in {source} must be strictly positive.")
    return vector


def _load_latent_norm_stats(
    norm_path: str,
    *,
    backend_args: dict[str, str] | None,
    z_dim: int,
    dtype: torch.dtype,
    device: str,
    expected_checkpoint_path: str | None = None,
    require_checkpoint_identity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object] | None]:
    """Load latent statistics, inverse standard deviation, and checkpoint identity."""
    if norm_path.lower().endswith(".json"):
        norm_stats = easy_io.load(norm_path, backend_args=backend_args)
    else:
        norm_stats = easy_io.load(norm_path, backend_args=backend_args, map_location="cpu", weights_only=True)
    if not isinstance(norm_stats, Mapping):
        raise TypeError(
            f"Latent-normalization sidecar {norm_path} must contain a mapping, got {type(norm_stats).__name__}."
        )

    stats_z_dim = norm_stats.get("z_dim")
    if stats_z_dim is not None and (isinstance(stats_z_dim, bool) or not isinstance(stats_z_dim, int)):
        raise ValueError(f"Latent-normalization z_dim in {norm_path} must be an integer, got {stats_z_dim!r}.")
    if isinstance(stats_z_dim, int) and stats_z_dim != z_dim:
        raise ValueError(f"Latent-normalization z_dim in {norm_path} is {stats_z_dim}, expected {z_dim}.")
    if "mean" not in norm_stats or "std" not in norm_stats:
        raise ValueError(f"Latent-normalization sidecar {norm_path} must contain mean and std entries.")
    source_checkpoint, normalized_checkpoint_identity = extract_checkpoint_provenance(
        norm_stats,
        source=norm_path,
    )
    if normalized_checkpoint_identity is not None or require_checkpoint_identity:
        if source_checkpoint != expected_checkpoint_path:
            raise ValueError(
                f"Latent-normalization sidecar {norm_path} was computed for checkpoint "
                f"{source_checkpoint!r}, expected {expected_checkpoint_path!r}."
            )
        if not normalized_checkpoint_identity:
            raise ValueError(
                f"Latent-normalization sidecar {norm_path} must contain source_checkpoint_identity "
                "when checkpoint/statistics matching is required."
            )

    mean_cpu = _coerce_latent_norm_vector(
        norm_stats["mean"],
        field_name="mean",
        z_dim=z_dim,
        source=norm_path,
    )  # [C]
    std_cpu = _coerce_latent_norm_vector(
        norm_stats["std"],
        field_name="std",
        z_dim=z_dim,
        source=norm_path,
        strictly_positive=True,
    )  # [C]
    mean = mean_cpu.to(dtype=dtype, device=device)  # [C]
    std = std_cpu.to(dtype=dtype, device=device)  # [C]
    mean_finite_mask = torch.isfinite(mean)  # [C]
    std_finite_positive_mask = torch.isfinite(std) & (std > 0)  # [C]
    if not bool(mean_finite_mask.all().item()):
        raise ValueError(f"Latent-normalization mean in {norm_path} is non-finite after conversion to {dtype}.")
    if not bool(std_finite_positive_mask.all().item()):
        raise ValueError(
            f"Latent-normalization std in {norm_path} must remain finite and positive after conversion to {dtype}."
        )
    inv_std = std.reciprocal()  # [C]
    inv_std_finite_mask = torch.isfinite(inv_std)  # [C]
    if not bool(inv_std_finite_mask.all().item()):
        raise ValueError(f"Latent-normalization inverse std in {norm_path} is non-finite after conversion to {dtype}.")
    return mean, inv_std, normalized_checkpoint_identity


def _resolve_checkpoint_identity_distributed(
    checkpoint_path: str,
    credentials_path: str,
) -> dict[str, object]:
    """Resolve checkpoint identity once and propagate success or failure to every rank."""
    result: object = None
    if get_rank() == 0:
        try:
            result = {
                "identity": resolve_checkpoint_identity(checkpoint_path, credentials_path),
            }
        except Exception as exc:
            result = {
                "error": f"{type(exc).__name__}: {exc}",
            }
    result = broadcast_object(result, src=0)
    if not isinstance(result, Mapping):
        raise RuntimeError(f"Failed to resolve checkpoint identity for {checkpoint_path}: invalid broadcast result.")
    error = result.get("error")
    if error is not None:
        raise RuntimeError(f"Failed to resolve checkpoint identity for {checkpoint_path}: {error}")
    identity = result.get("identity")
    if not isinstance(identity, Mapping) or not identity:
        raise RuntimeError(f"Failed to resolve checkpoint identity for {checkpoint_path}: missing identity.")
    return dict(identity)


def _extract_visual_tokenizer_state_dict(model_state: Mapping[str, Any]) -> dict[str, Any]:
    """Extract bare AutoencoderKL state from a full TokenizerModel checkpoint."""
    network_state = {
        key.removeprefix("network."): value for key, value in model_state.items() if key.startswith("network.")
    }
    return network_state if network_state else dict(model_state)


def _get_dcp_unexpected_visual_keys(load_info: DCPModelLoadInfo) -> list[str]:
    """Return unexpected keys owned by the tokenizer network from a DCP report."""
    return [key.removeprefix("network.") for key in load_info.unexpected_checkpoint_keys if key.startswith("network.")]


def _validate_uniae_checkpoint_keys(missing: list[str], unexpected: list[str], checkpoint_path: str) -> None:
    """Reject promoted checkpoints that do not fully cover the visual tokenizer."""
    if missing:
        raise RuntimeError(
            f"UniAE checkpoint {checkpoint_path} is missing {len(missing)} visual model keys (sample: {missing[:5]})."
        )
    invalid_unexpected = [key for key in unexpected if not key.startswith(_IGNORED_LEGACY_CHECKPOINT_PREFIXES)]
    if invalid_unexpected:
        raise RuntimeError(
            f"UniAE checkpoint {checkpoint_path} has {len(invalid_unexpected)} unexpected visual model keys "
            f"(sample: {invalid_unexpected[:5]})."
        )


def load_noncausal_latent_stats(
    *,
    vae_pth: str,
    latent_norm_path: str,
    object_store_credential_path_pretrained: str,
    z_dim: int,
    dtype: torch.dtype,
    device: str,
    require_latent_norm_checkpoint_match: bool,
) -> tuple[torch.Tensor, torch.Tensor, bool]:  # returns [C],[C],legacy checkpoint flag
    # Per-channel latent normalization stats — loaded from a file paired with the
    # tokenizer checkpoint: <ckpt_stem>_latent_norm.pt (same directory, same bucket).
    # Storing stats alongside the checkpoint prevents silent divergence when the
    # checkpoint is updated.
    if not vae_pth:
        raise ValueError("vae_pth must be provided to load latent normalization stats")
    vae_pth_str = str(vae_pth)
    is_legacy_checkpoint = _is_legacy_checkpoint_file(vae_pth_str)
    # Legacy files use a paired <checkpoint_stem>_latent_norm.pt sidecar.
    if latent_norm_path:
        norm_pth = latent_norm_path
    elif is_legacy_checkpoint:
        norm_pth = _derive_legacy_latent_norm_path(vae_pth_str)
    else:
        raise ValueError("latent_norm_path is required when vae_pth points to a DCP checkpoint directory.")
    if norm_pth.startswith("s3://"):
        norm_backend_args = {
            "backend": "s3",
            "s3_credential_path": object_store_credential_path_pretrained,
        }
    else:
        norm_backend_args = None
    mean, inv_std, source_checkpoint_identity = _load_latent_norm_stats(
        norm_pth,
        backend_args=norm_backend_args,
        z_dim=z_dim,
        dtype=dtype,
        device=device,
        expected_checkpoint_path=vae_pth_str,
        require_checkpoint_identity=require_latent_norm_checkpoint_match,
    )  # [C],[C],checkpoint identity
    if source_checkpoint_identity is not None:
        current_checkpoint_identity = _resolve_checkpoint_identity_distributed(
            vae_pth_str,
            object_store_credential_path_pretrained,
        )
        if current_checkpoint_identity != source_checkpoint_identity:
            raise ValueError(
                f"Latent-normalization sidecar {norm_pth} checkpoint identity does not match the current "
                f"checkpoint at {vae_pth_str}; regenerate statistics from the exact checkpoint being promoted."
            )
    return mean, inv_std, is_legacy_checkpoint


def load_noncausal_visual_checkpoint(
    *,
    autoencoder: nn.Module,
    vae_pth: str,
    is_legacy_checkpoint: bool,
    object_store_credential_path_pretrained: str,
) -> None:
    dcp_unexpected_keys: list[str] = []
    if is_legacy_checkpoint:
        if str(vae_pth).startswith("s3://"):
            backend_args = {
                "backend": "s3",
                "s3_credential_path": object_store_credential_path_pretrained,
            }
        else:
            backend_args = None
        state_dict = load_torch_checkpoint(
            vae_pth,
            backend_args=backend_args,
            map_location="cpu",
        )
        if "model" in state_dict:
            model_state = state_dict["model"]
        elif "state_dict" in state_dict:
            model_state = state_dict["state_dict"]
        else:
            model_state = state_dict
        model_state = _extract_visual_tokenizer_state_dict(model_state)
    else:
        state_dict = load_dcp_model_checkpoint(
            autoencoder,
            vae_pth,
            checkpoint_key_prefix="network.",
            s3_credential=object_store_credential_path_pretrained,
        )
        model_state = state_dict["model"]
        dcp_load_info = state_dict[DCP_MODEL_LOAD_INFO_KEY]
        if not isinstance(dcp_load_info, DCPModelLoadInfo):
            raise TypeError(f"Invalid DCP model load info: {type(dcp_load_info).__name__}")
        dcp_unexpected_keys = _get_dcp_unexpected_visual_keys(dcp_load_info)
    missing, unexpected = autoencoder.load_state_dict(model_state, strict=False)
    all_unexpected = [*unexpected, *dcp_unexpected_keys]
    _validate_uniae_checkpoint_keys(missing, all_unexpected, str(vae_pth))
    if all_unexpected:
        log.info(f"Ignored {len(all_unexpected)} non-visual checkpoint keys (e.g., {all_unexpected[:3]}).")
    log.info(f"Loaded checkpoint from {vae_pth}")
