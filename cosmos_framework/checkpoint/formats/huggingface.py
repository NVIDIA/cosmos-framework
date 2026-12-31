# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Hugging Face checkpoint format helpers."""

"""Distributed safetensors loading and HF→Cosmos3 weight conversion.

Layered API
-----------

Three layers of functionality, lowest first:

1. **Multi-rank checkpoint I/O** — :class:`MultiRankCheckpointLoader` distributes
   safetensors file reads across the FSDP ``dp_shard`` ranks and then
   broadcasts each tensor to every rank.  It is checkpoint-format-agnostic:
   it just yields ``(name, tensor)`` pairs from the raw HF state dict.

2. **Name / weight conversion** — Per-family converters translate raw HF
   parameter names (and optionally shard the tensor along FSDP / EP axes)
   into the Cosmos3 VFM layout:

   - :func:`convert_weight_from_qwen3_hf`         — Qwen3 VL / LLM (dense + MoE).
   - :func:`convert_weight_from_nemotron_vl_hf`   — Nemotron-3 Dense VL (hybrid 56-block layout).
   - :func:`convert_weight_from_nemotron_llm_hf`  — Nemotron-3 pure LLM.

   For the generic VLM path, :func:`_make_name_converter` consumes the model's
   ``_checkpoint_conversion_mapping`` (transformers v4) or falls back to
   suffix-lookup against the model's own state dict (transformers v5).

3. **High-level loaders** — Composing the above:

   - :func:`load_language_model` — loads HF text-tower weights into the MoT
     language model.  Auto-detects the checkpoint format
     (:func:`detect_vlm_checkpoint_format`).
   - :func:`load_vlm_model` — generic loader for HF VLM checkpoints into an
     FSDP-wrapped ``HFModel``; honors a skip-pattern overlay.  Also handles
     the ``nvidia/Cosmos3-Edge`` indexed-snapshot layout — see
     :func:`_detect_indexed_snapshot`.

Borrowed from cosmos_rl's ``MultiRankWeightLoader`` (renamed to
``MultiRankCheckpointLoader`` here) with modifications for loading from
S3 / GCS and support for Cosmos3 VFM models.
https://github.com/nvidia-cosmos/cosmos-rl/blob/main/cosmos_rl/utils/multi_rank_weight_loader.py
"""


import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed as dist
from safetensors.torch import load as load_safetensors
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, distribute_tensor

from cosmos_framework.checkpoint.dcp import TEXT_VALUE_SCALE_PREFIX, validate_text_value_scale_keys
from cosmos_framework.checkpoint.formats.hf_vlm_rules import is_moe_vlm, tensor_names_to_skip_for
from cosmos_framework.checkpoint.replicated import load_on_rank_zero
from cosmos_framework.configs.core.flags import INTERNAL
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
    is_expert_weight,
    match_expert_layout,
)
from cosmos_framework.parallelism.context import is_rank0
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.transforms.lora import LoraInjectedLinear

if TYPE_CHECKING:
    from cosmos_framework.checkpoint.pretrained_models_downloader import (
        has_model_weights as has_model_weights,
    )
    from cosmos_framework.checkpoint.pretrained_models_downloader import (
        maybe_download_hf_model_from_s3 as maybe_download_hf_model_from_s3,
    )
    from cosmos_framework.checkpoint.pretrained_models_downloader import (
        parallel_download_s3_prefix_to_dir as parallel_download_s3_prefix_to_dir,
    )
    from cosmos_framework.checkpoint.pretrained_models_downloader import (
        s3_dir_exists as s3_dir_exists,
    )


def __getattr__(name: str) -> Any:
    # Keep existing downloader import paths without loading its standalone I/O dependencies
    # when inference only needs checkpoint readers to construct a network.
    if name in {
        "has_model_weights",
        "maybe_download_hf_model_from_s3",
        "parallel_download_s3_prefix_to_dir",
        "s3_dir_exists",
    }:
        from cosmos_framework.checkpoint import pretrained_models_downloader

        return getattr(pretrained_models_downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Optional dependencies of the HF export functions below (callbacks/hf_export.py's module statements).
try:
    from safetensors.torch import save_file as _safetensors_save_file
except ImportError:
    _safetensors_save_file = None

try:
    from transformers import AutoTokenizer, GenerationConfig
except ImportError:
    AutoTokenizer = None
    GenerationConfig = None


def _load_bundled_vision_tower(local_dir: str | None) -> tuple[str, dict, dict] | None:
    """Locate a checkpoint-local Edge vision tower bundle.

    Returns ``(weights_file, ve_cfg, top_cfg)`` when ``local_dir`` contains
    ``vision_encoder/model.safetensors``, else ``None``. Config resolution
    mirrors the hub branch's standalone-first convention:

    * ``vision_encoder/config.json`` when present — ``export_model --vit``
      writes a self-describing one (``vision_config`` + ``projector_config``
      + the multimodal token ids), so ``top_cfg`` is the same dict.
    * else the dir's top-level ``config.json`` (a raw hub snapshot, which
      folds the spec and token ids into the top-level config).
    * a standalone file without token ids (older layout) still sources the
      ids from the top-level config.
    """
    if not local_dir:
        return None
    weights = Path(local_dir) / "vision_encoder" / "model.safetensors"
    if not weights.is_file():
        return None
    standalone = weights.parent / "config.json"
    if standalone.is_file():
        with open(standalone) as f:
            ve_cfg = json.load(f)
    else:
        with open(Path(local_dir) / "config.json") as f:
            ve_cfg = json.load(f)
    if "image_token_id" in ve_cfg:
        top_cfg = ve_cfg
    else:
        with open(Path(local_dir) / "config.json") as f:
            top_cfg = json.load(f)
    return str(weights), ve_cfg, top_cfg


def resolve_nemotron_vision_tower_artifact(self: Any, hf_repo: str) -> tuple[str, dict, dict]:
    """Resolve the existing local-first Nemotron vision tower artifact tuple."""
    # Local-first: prefer a checkpoint-bundled ``vision_encoder/`` (written
    # by ``export_model`` with the default ``--vit``, or present in a full
    # hub snapshot dir) over a live hub download.
    bundled = _load_bundled_vision_tower(getattr(self, "_local_checkpoint_dir", None))
    if bundled is not None:
        weights_file, ve_cfg, top_cfg = bundled
        log.info(f"Edge vision tower: loading from checkpoint-local bundle {Path(weights_file).parent}")
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        def _hub_error(filename: str) -> RuntimeError:
            return RuntimeError(
                f"Failed to download '{filename}' from Hugging Face repo '{hf_repo}' "
                "(required to build the Cosmos3-Edge vision tower for image/video prompts). "
                "Likely causes: offline environment or cold HF cache, the repo is private or "
                "gated, or HF_TOKEN is missing/expired. Re-exporting the checkpoint with the "
                "default --vit bundles vision_encoder/ into it, making inference "
                "self-contained (no hub access needed)."
            )

        log.info(f"Edge vision tower: no checkpoint-local bundle; downloading from HF repo '{hf_repo}'")
        try:
            config_file = hf_hub_download(hf_repo, "config.json")
        except Exception as e:
            raise _hub_error("config.json") from e
        with open(config_file) as f:
            top_cfg = json.load(f)
        # The SigLIP2 + projector spec normally lives in a standalone
        # ``vision_encoder/config.json``, but the public ``nvidia/Cosmos3-Edge``
        # repo ships only the weights under ``vision_encoder/`` and folds the
        # spec into the top-level ``config.json``. Prefer the standalone file
        # when present, else fall back to the top-level config.
        try:
            with open(hf_hub_download(hf_repo, "vision_encoder/config.json")) as f:
                ve_cfg = json.load(f)
        except EntryNotFoundError:
            # Also covers LocalEntryNotFoundError: with a warm offline cache
            # the (nonexistent) standalone file is never cached, so keep
            # falling back to the top-level config instead of hard-failing.
            ve_cfg = top_cfg
        except Exception as e:
            raise _hub_error("vision_encoder/config.json") from e
        try:
            weights_file = hf_hub_download(hf_repo, "vision_encoder/model.safetensors")
        except Exception as e:
            raise _hub_error("vision_encoder/model.safetensors") from e
    return weights_file, ve_cfg, top_cfg


def load_nemotron_vision_tower_weights(
    encoder: Any,
    weights_file: str,
    load_file: Callable[[str], dict],
) -> None:
    """Load the existing Nemotron vision tower state into ``encoder``."""
    state = load_file(weights_file)
    # Weights are prefixed ``model.visual.*`` / ``model.projector.*``; strip
    # the ``model.`` prefix to match the encoder's ``visual.*`` / ``projector.*``.
    state = {k[len("model.") :]: v for k, v in state.items()}
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Vision tower weight load mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")


# Prefixes stripped when matching checkpoint keys to model state-dict keys.
# Order matters: longest first.  For each model key, the longest matching
# prefix is stripped (yielding the most specific tail) before we record it
# in the lookup table.  The trailing empty string acts as a default that
# leaves keys without any known prefix unchanged.
# Ref: cosmos-rl cosmos_rl/policy/model/hf_models/__init__.py:465-472.
_VLM_KEY_PREFIXES: tuple[str, ...] = (
    "model.language_model.model.",
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
    "",
)

_HF_URI_PREFIX = "hf://"


def _looks_like_hf_repo_id(checkpoint_path: str) -> bool:
    """Return True for unambiguous bare Hugging Face repo IDs.

    Explicit ``hf://`` paths are handled separately.  For bare paths, require the
    common ``namespace/repo`` shape so local relative paths such as ``ckpt`` are
    not silently treated as Hub repos.
    """
    if os.path.exists(os.path.expanduser(checkpoint_path)):
        return False
    if checkpoint_path.startswith(("/", "./", "../", "~")):
        return False
    if "://" in checkpoint_path:
        return False
    return re.fullmatch(r"[\w.-]+/[\w.-]+", checkpoint_path) is not None


def download_hf_safetensors_snapshot(
    checkpoint_path: str, *, with_root_config: bool = False, revision: str | None = None
) -> str:
    """Download safetensors and optionally their root config from the same Hub snapshot."""
    from huggingface_hub import snapshot_download

    from cosmos_framework.utils.checkpoint_db import CheckpointConfig

    repo_id = checkpoint_path.removeprefix(_HF_URI_PREFIX).rstrip("/")
    if revision is None:
        registered = CheckpointConfig.maybe_from_uri(f"s3://bucket/cosmos3/pretrained/huggingface/{repo_id}")
        revision = registered.hf.revision if registered is not None and registered.hf.repository == repo_id else None
    hf_home = os.environ.get("HF_HOME")
    cache_dir = os.path.join(hf_home, "hub") if hf_home else None
    token = os.environ.get("HF_TOKEN")
    log.info(f"Resolving Hugging Face checkpoint: {repo_id}", rank0_only=False)
    patterns = ["*.safetensors", "*.safetensors.index.json"]
    if with_root_config:
        patterns.append("config.json")
    local_path = snapshot_download(
        repo_id=repo_id,
        **({"revision": revision} if revision is not None else {}),
        token=token,
        cache_dir=cache_dir,
        allow_patterns=patterns,
    )
    log.info(f"Resolved Hugging Face checkpoint {repo_id} to {local_path}", rank0_only=False)
    return local_path


def is_hf_checkpoint_candidate(checkpoint_path: str) -> bool:
    """Whether ``checkpoint_path`` is an explicit ``hf://`` URI or an unambiguous bare ``org/repo`` Hub id."""
    return checkpoint_path.startswith(_HF_URI_PREFIX) or _looks_like_hf_repo_id(checkpoint_path)


# Former private names, still used by the loaders below.
_download_hf_checkpoint = download_hf_safetensors_snapshot
_is_hf_checkpoint_candidate = is_hf_checkpoint_candidate


def _download_pinned_hf_snapshot(checkpoint_path: str, *, with_root_config: bool) -> str:
    """Resolve the ref on global rank zero, then use that commit in every rank's local Hub cache."""
    # snapshot_download returns .../snapshots/<commit> even on an offline cache hit.
    snapshot = load_on_rank_zero(lambda: _download_hf_checkpoint(checkpoint_path, with_root_config=with_root_config))
    commit = Path(snapshot).name
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Expected a Hub snapshot pinned to a commit, got {snapshot!r}")

    # Report a failed cache lookup to all peers before any shard group starts reading metadata.
    error = None
    if dist.get_rank() != 0:
        try:
            snapshot = _download_hf_checkpoint(checkpoint_path, with_root_config=with_root_config, revision=commit)
            if Path(snapshot).name != commit:
                raise ValueError(f"Resolved unexpected snapshot {snapshot!r}")
        except Exception as exc:
            error = f"Rank {dist.get_rank()} failed to load {checkpoint_path!r} at {commit}: {exc}"
    errors: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    for failure in errors:
        if failure is not None:
            raise RuntimeError(failure)
    return snapshot


def _make_backend_args(checkpoint_path: str, credential_path: str | None) -> dict[str, str | None] | None:
    if checkpoint_path.startswith("s3://"):
        return {
            "backend": "s3",
            "s3_credential_path": credential_path,
        }
    return None


def _list_safetensors_files(
    checkpoint_path: str,
    backend_args: dict[str, str | None] | None,
) -> list[str]:
    return list(
        easy_io.list_dir_or_file(
            checkpoint_path,
            list_dir=False,
            list_file=True,
            suffix="safetensors",
            recursive=False,
            backend_args=backend_args,
        )
    )


_ROOT_INDEX_FILENAME = "model.safetensors.index.json"


def _flat_weight_map(text: str, root: str) -> dict[str, str]:
    """A present index must map tensor names to files inside the checkpoint root."""
    try:
        index = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid {_ROOT_INDEX_FILENAME} in {root!r}: {error}") from error
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"Missing or empty weight_map in {_ROOT_INDEX_FILENAME} of {root!r}")
    for name, file in weights.items():
        path = Path(file) if isinstance(file, str) else None
        if path is None or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in file or "://" in file:
            raise ValueError(f"Invalid shard {file!r} for {name!r} in {_ROOT_INDEX_FILENAME} of {root!r}")
        weights[name] = str(path)
    return weights


# ── Indexed-snapshot support (nvidia/Cosmos3-Edge layout) ────────────────────
#
# The nvidia/Cosmos3-Edge repo ships no top-level *.safetensors; a root
# ``model.safetensors.index.json`` maps the reasoner keys into subdirectory
# shard files that also carry DiT-generation tensors absent from the index.
# Only the indexed keys are read (remapped to canonical model keys); everything
# else in those shard files is left untouched.

# Known-good sha256 of ``vision_encoder/model.safetensors`` (be935d6) — see
# :func:`_verify_edge_vision_shard_hash` for why loading must be pinned to it.
_EDGE_VISION_SHARD_RELPATH = "vision_encoder/model.safetensors"
_EDGE_VISION_SHARD_SHA256 = "2180ad739ecc96b5c1e9386892d3c5c08bfa42b9cdab9aabc53b028671db89b3"


# Gen-pathway-only tensors in the nvidia/Cosmos3-Edge root index: the reasoner has
# no module for them, so detection skips them (unknown keys still fail loudly).
_EDGE_INDEX_GEN_ONLY_KEY_RE = re.compile(r"^layers\.\d+\.self_attn\.k_norm_und_for_gen\.weight$")


def convert_key_from_cosmos3_edge_index(name: str) -> str | None:
    """Map a nvidia/Cosmos3-Edge root-index reasoner key to the canonical
    ``Cosmos3EdgeForConditionalGeneration`` state-dict key.

    The root index uses the public Edge reasoner manifest layout (28
    ``layers.{N}`` blocks, each carrying attention + MLP), while the model
    uses the 28-paired / 56-block ``model.language_model.layers.*`` layout:
    block ``2N`` is attention (``mixer.{q,k,v,o}_proj``), block ``2N+1`` is
    MLP (``mixer.{up,down}_proj``).

    Key mapping (index → model)::

        layers.{N}.self_attn.to_{q,k,v}.weight → model.language_model.layers.{2N}.mixer.{q,k,v}_proj.weight
        layers.{N}.self_attn.to_out.weight     → model.language_model.layers.{2N}.mixer.o_proj.weight
        layers.{N}.input_layernorm.weight      → model.language_model.layers.{2N}.norm.weight
        layers.{N}.mlp.{up,down}_proj.weight   → model.language_model.layers.{2N+1}.mixer.{up,down}_proj.weight
        layers.{N}.post_attention_layernorm.weight → model.language_model.layers.{2N+1}.norm.weight
        embed_tokens.weight → model.language_model.embeddings.weight
        norm.weight         → model.language_model.norm_f.weight
        lm_head.weight      → lm_head.weight
        model.visual.* / model.projector.* → unchanged

    Returns:
        The canonical model key, or None for keys outside the known reasoner
        manifest (callers fail loudly on None — see :func:`_detect_indexed_snapshot`).
    """
    if name.startswith(("model.visual.", "model.projector.")):
        return name
    flat = {
        "embed_tokens.weight": "model.language_model.embeddings.weight",
        "norm.weight": "model.language_model.norm_f.weight",
        "lm_head.weight": "lm_head.weight",
    }
    if name in flat:
        return flat[name]
    m = re.match(r"layers\.(\d+)\.(.+)$", name)
    if m is None:
        return None
    n, rest = int(m.group(1)), m.group(2)
    # (paired-block offset, model tail): even block = attention, odd block = MLP.
    table = {
        "self_attn.to_q.weight": (0, "mixer.q_proj.weight"),
        "self_attn.to_k.weight": (0, "mixer.k_proj.weight"),
        "self_attn.to_v.weight": (0, "mixer.v_proj.weight"),
        "self_attn.to_out.weight": (0, "mixer.o_proj.weight"),
        "input_layernorm.weight": (0, "norm.weight"),
        "mlp.up_proj.weight": (1, "mixer.up_proj.weight"),
        "mlp.down_proj.weight": (1, "mixer.down_proj.weight"),
        "post_attention_layernorm.weight": (1, "norm.weight"),
    }
    if rest not in table:
        return None
    offset, tail = table[rest]
    return f"model.language_model.layers.{2 * n + offset}.{tail}"


class _IndexedSnapshot(NamedTuple):
    """Parsed root-index manifest of an indexed snapshot."""

    files: list[str]  # unique subdir-relative shard paths, sorted
    key_map: dict[str, str]  # raw root-index key -> canonical model state-dict key


def _detect_indexed_snapshot(checkpoint_path: str) -> _IndexedSnapshot | None:
    """Detect the indexed-snapshot layout; None keeps the existing flat path.

    Triggers only when ALL of the following hold (every other layout —
    nano/super/llava flat snapshots, S3 URIs, bare HF repo ids — returns None
    and flows through the unchanged top-level-glob path):

    - ``checkpoint_path`` is a local directory,
    - it contains NO top-level ``*.safetensors``,
    - it has a root ``model.safetensors.index.json`` whose ``weight_map``
      references shard files in subdirectories.

    Once the layout matches, any inconsistency is a hard error (unmappable
    index keys, two index keys colliding onto one model key, missing shard
    files) — half-loading a checkpoint must never pass silently. Sole exception:
    the gen-only allowlist (:data:`_EDGE_INDEX_GEN_ONLY_KEY_RE`) is skipped.
    """
    if not os.path.isdir(checkpoint_path):
        return None
    with os.scandir(checkpoint_path) as entries:
        if any(entry.name.endswith(".safetensors") and entry.is_file() for entry in entries):
            return None
    index_path = os.path.join(checkpoint_path, _ROOT_INDEX_FILENAME)
    if not os.path.isfile(index_path):
        return None
    with open(index_path) as f:
        weight_map: dict[str, str] = json.load(f).get("weight_map") or {}
    if not weight_map or not any("/" in rel_path for rel_path in weight_map.values()):
        return None

    key_map: dict[str, str] = {}
    unmapped: list[str] = []
    for raw_key in weight_map:
        if _EDGE_INDEX_GEN_ONLY_KEY_RE.match(raw_key):
            continue  # known gen-pathway tensor with no reasoner module — skip, not an error
        dest_key = convert_key_from_cosmos3_edge_index(raw_key)
        if dest_key is None:
            unmapped.append(raw_key)
        else:
            key_map[raw_key] = dest_key
    if unmapped:
        raise ValueError(
            f"Indexed snapshot at '{checkpoint_path}': {len(unmapped)} root-index "
            f"key(s) have no canonical model-key mapping. First up to 10: {sorted(unmapped)[:10]}"
        )
    if len(set(key_map.values())) != len(key_map):
        by_dest: dict[str, list[str]] = {}
        for raw_key, dest_key in key_map.items():
            by_dest.setdefault(dest_key, []).append(raw_key)
        collisions = {d: sorted(raws) for d, raws in sorted(by_dest.items()) if len(raws) > 1}
        raise ValueError(
            f"Indexed snapshot at '{checkpoint_path}': multiple root-index keys "
            f"map to the same model key (first up to 5): {dict(list(collisions.items())[:5])}"
        )

    files = sorted(set(weight_map.values()))
    missing_files = [f for f in files if not os.path.isfile(os.path.join(checkpoint_path, f))]
    if missing_files:
        raise FileNotFoundError(
            f"Indexed snapshot at '{checkpoint_path}': shard file(s) referenced by "
            f"{_ROOT_INDEX_FILENAME} not found: {missing_files}"
        )
    return _IndexedSnapshot(files=files, key_map=key_map)


def _verify_edge_vision_shard_hash(checkpoint_path: str, files: list[str]) -> None:
    """G2 guard: refuse to load a changed ``vision_encoder/model.safetensors``.

    This pipeline keeps the OLD patch-embedding weight-layout convention; an
    upstream re-export in a different convention (e.g. transformers-main's
    native layout) would load without error and silently corrupt vision
    features — see outputs/audit/cosmos3_edge_native_vision_layout_bug.md.
    Runs on every rank: a rank-0-only raise would hang the peers at the next
    collective (shared-storage page cache makes the repeat reads cheap).
    """
    if _EDGE_VISION_SHARD_RELPATH not in files:
        return
    shard_path = os.path.join(checkpoint_path, _EDGE_VISION_SHARD_RELPATH)
    with open(shard_path, "rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != _EDGE_VISION_SHARD_SHA256:
        raise ValueError(
            f"{shard_path}: sha256 mismatch (expected {_EDGE_VISION_SHARD_SHA256}, "
            f"got {actual}): upstream vision weights changed — re-verify the "
            "patch-embedding layout convention (see "
            "outputs/audit/cosmos3_edge_native_vision_layout_bug.md) before training"
        )
    log.info(f"G2 guard: {_EDGE_VISION_SHARD_RELPATH} sha256 verified ({actual[:16]}…)")


def _get_local_rank_and_size(device_mesh: DeviceMesh) -> tuple[int, int]:
    """Get the local rank and size of a device mesh.

    Args:
        device_mesh: The device mesh to get the attributes from.

    Returns:
        A tuple of (local rank, size).
    """
    return device_mesh.get_local_rank(), device_mesh.size()


def _shard_tensor_on_fsdp_mesh(
    tensor: torch.Tensor,
    parallel_dims: ParallelDims | None,
) -> torch.Tensor:
    """Slice ``tensor`` along dim 0 according to the FSDP ``dp_shard`` mesh.

    Returns the rank-local shard when ``dp_shard`` is enabled, otherwise the
    full tensor (made contiguous).  Requires that ``tensor.shape[0]`` is
    divisible by ``dp_shard_size`` — this is a hard requirement of the even-
    split semantics; uneven splits should go through :func:`_shard_first_dim`.

    Args:
        tensor: The tensor to shard.
        parallel_dims: Parallel dims object, or None for single-rank.

    Returns:
        Contiguous rank-local shard (or full tensor if dp_shard is disabled).
    """
    if parallel_dims is None or not parallel_dims.dp_shard_enabled:
        return tensor.contiguous()

    fsdp_rank, fsdp_size = _get_local_rank_and_size(parallel_dims.dp_shard_mesh)
    if tensor.shape[0] % fsdp_size != 0:
        raise ValueError(f"Shard shape {tensor.shape} is not divisible by dp_shard_size {fsdp_size} on dim 0")
    shard = tensor.chunk(chunks=fsdp_size, dim=0)[fsdp_rank]
    return shard.contiguous()


def _get_dp_shard_mesh(parallel_dims: ParallelDims | None) -> DeviceMesh | None:
    """Get the dp_shard mesh from the parallel dimensions.

    Args:
        parallel_dims: The parallel dimensions to use for the conversion.

    Returns:
        The dp_shard mesh, or None if dp_shard is not enabled.
    """
    if parallel_dims is not None and parallel_dims.dp_shard_enabled:
        return parallel_dims.dp_shard_mesh
    else:
        return None


def _build_model_key_by_tail(state_dict: dict) -> dict[str, str]:
    """Build a ``tail → model_key`` lookup table for suffix-based key matching.

    For each model key, strip the longest matching prefix in
    ``_VLM_KEY_PREFIXES`` and record ``tail -> model_key``.  The longest
    prefix yields the shortest, most specific tail.  The trailing empty
    prefix in ``_VLM_KEY_PREFIXES`` ensures keys with no known prefix map
    to themselves as their own tail.
    """
    table: dict[str, str] = {}
    for model_key in state_dict:
        for pfx in _VLM_KEY_PREFIXES:
            if model_key.startswith(pfx):
                tail = model_key[len(pfx) :]
                if tail and tail not in table:
                    table[tail] = model_key
                    break
    return table


# Defined in hf_vlm_rules (light, shared with callers that bring their own loader); former private name.
_is_moe_vlm = is_moe_vlm


def _make_name_converter(
    state_dict: dict,
    hf_conv_map: dict[str, str] | None,
) -> Callable[[str], str]:
    """Return a callable that maps checkpoint keys to model keys.

    Two strategies, matching cosmos-rl's flow:
    1. If ``hf_conv_map`` is non-empty (transformers v4 pre-computed pattern
       mapping), apply each pattern/replacement as a regex substitution and
       return on the first match (no further fallback).
    2. Otherwise (transformers v5 or no map), use a direct-match against the
       model's state dict, then a longest-prefix-stripped suffix lookup
       through ``_VLM_KEY_PREFIXES``.  Names that match nothing are returned
       unchanged (the caller is responsible for filtering / raising).
    """
    model_key_by_tail = _build_model_key_by_tail(state_dict)

    def convert(name: str) -> str:
        if hf_conv_map:
            for pattern, replacement in hf_conv_map.items():
                if re.search(pattern, name):
                    return re.sub(pattern, replacement, name)
            return name
        if name in state_dict:
            return name
        for pfx in _VLM_KEY_PREFIXES:
            if name.startswith(pfx):
                tail = name[len(pfx) :]
                if tail and tail in model_key_by_tail:
                    return model_key_by_tail[tail]
        return name

    return convert


class MultiRankCheckpointLoader:
    """Multi-rank loader for model weights stored as safetensors files.

    Files in the checkpoint directory are statically partitioned across the
    ranks of the ``dp_shard`` sub-mesh by ``file_idx % world_size``.  Each
    rank reads its assigned files locally and the per-tensor data is later
    broadcast (via :meth:`broadcast_tensor`) so every rank ends up with the
    full tensor before sharding.

    When constructed with ``dp_shard_mesh=None`` the loader degrades to a
    single-rank fallback: ``world_size = 1``, every rank reads every file,
    and broadcasts are no-ops.

    Renamed from cosmos-rl's ``MultiRankWeightLoader`` and extended to load
    from S3 / GCS via easy_io and to support Cosmos3 VFM models.
    https://github.com/nvidia-cosmos/cosmos-rl/blob/main/cosmos_rl/utils/multi_rank_weight_loader.py
    """

    # Mapping from dtype to integer for broadcasting
    DTYPE_TO_INT = {
        torch.float32: 0,
        torch.float16: 1,
        torch.bfloat16: 2,
        torch.int64: 3,
        torch.int32: 4,
        torch.int8: 5,
        torch.uint8: 6,
        torch.float8_e4m3fn: 7,
        torch.float8_e5m2: 8,
    }
    # Mapping from integer to dtype for broadcasting
    INT_TO_DTYPE = {v: k for k, v in DTYPE_TO_INT.items()}

    def __init__(self, dp_shard_mesh: DeviceMesh | None, dp_replicate_mesh: DeviceMesh | None = None) -> None:
        """Initialize the multi-rank weight loader.

        Args:
            dp_shard_mesh: 1-D ``dp_shard`` mesh, or None if dp_shard is not
                enabled.  Callers should obtain this via
                :func:`_get_dp_shard_mesh` so the ``parallel_dims is None`` and
                ``dp_shard <= 1`` cases collapse to the single-rank fallback.
            dp_replicate_mesh: Optional replica dimension. Only its rank-zero shard group reads files;
                peers receive CPU tensors before the existing within-shard-group distribution.
        """
        self.replica_group: dist.ProcessGroup | None = (
            dp_replicate_mesh.get_group() if dp_replicate_mesh is not None else None
        )
        self.tensor_shards: dict[str, list[str]] | None = None
        self.weight_map: dict[str, str] | None = None
        if dp_shard_mesh is None:
            self.group = None
            self.rank = 0
            self.world_size = 1
        else:
            self.group = dp_shard_mesh.get_group()
            self.rank = dp_shard_mesh.get_local_rank()
            self.world_size = dp_shard_mesh.size()

    def load_files_parallel(
        self,
        checkpoint_path: str,
        credential_path: str | None,
        loading_device: torch.device,
        index: _IndexedSnapshot | None = None,
        validate_config: Callable[[Any], None] | None = None,
        strict_flat_export: bool = False,
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, tuple[list, int]],
        set[str],
    ]:
        """
        Load safetensors files in parallel across ranks.

        Args:
            checkpoint_path: Path to the model directory. Local paths and S3
                URIs are tried first; if no safetensors are found, explicit
                ``hf://org/model`` Hub URIs and bare ``org/model`` repo IDs
                fall back to Hugging Face.
            credential_path: Path to the credential file for S3/GCS.
            loading_device: Device to load tensors on.
            index: Optional indexed-snapshot manifest (from
                :func:`_detect_indexed_snapshot`).  When set: the shard list
                comes from the root index (no top-level listing, no HF
                fallback); only tensors named in ``index.key_map`` are kept
                (the shard files also carry DiT tensors that must NOT be
                loaded); kept tensors are renamed to canonical model keys at
                read time, BEFORE the cross-rank name gather, so all ranks
                collectivize on canonical names.  ``None`` (the default)
                preserves the existing behavior exactly.
            validate_config: Check the resolved checkpoint's root config, if present, before reading shards.
            strict_flat_export: Retain all source shards per tensor and read the optional root index.

        Returns:
            Tuple of (rank_tensors, rank_tensor_metadata, weights_of_ckpt_names):
            - rank_tensors: Dict mapping tensor names to tensors loaded by this rank.
            - rank_tensor_metadata: Dict mapping tensor names to (shape, dtype_int) tuples.
            - weights_of_ckpt_names: Set of all tensor names found by this rank.
        """
        rank_tensors = {}  # {tensor_name: tensor_data} for this rank
        rank_tensor_metadata = {}  # {tensor_name: (shape, dtype)} for this rank
        weights_of_ckpt_names = set()

        backend_args = _make_backend_args(checkpoint_path, credential_path)

        log.info(f"Loading safetensors files from: {checkpoint_path}", rank0_only=False)
        log.info(f"Credential path: {credential_path}", rank0_only=False)
        list_error: Exception | None = None
        if index is not None:
            # Indexed snapshot: shard list comes from the root-index manifest.
            safetensors_files = list(index.files)
        elif checkpoint_path.startswith(_HF_URI_PREFIX):
            safetensors_files: list[str] = []
        else:
            try:
                safetensors_files = (
                    load_on_rank_zero(lambda: _list_safetensors_files(checkpoint_path, backend_args))
                    if self.replica_group is not None
                    else _list_safetensors_files(checkpoint_path, backend_args)
                )
            except Exception as exc:
                if not _is_hf_checkpoint_candidate(checkpoint_path):
                    raise
                list_error = exc
                safetensors_files = []

        if not safetensors_files:
            if _is_hf_checkpoint_candidate(checkpoint_path):
                original_checkpoint_path = checkpoint_path
                with_root_config = validate_config is not None
                # Multi-rank: serialize the actual download through global rank 0
                # so we don't race on the shared HF cache. snapshot_download's
                # per-blob locks are unreliable on NFS/lustre under concurrent
                # access, and hitting HF from N ranks simultaneously also risks
                # rate-limiting; without this gate the snapshot dir can end up
                # with only config.json and the listing below fails.
                #
                # We do NOT need N downloads + N barriers. The Slurm job mounts
                # one shared HF cache (HF_HOME), so once rank 0 finishes the
                # download all other ranks share that cache. The second call to
                # _download_hf_checkpoint() on non-zero ranks therefore hits the
                # populated cache and just resolves the local snapshot path
                # (snapshot_download is idempotent on cache hits — no re-download,
                # no network). Strict exports synchronize by broadcasting the resolved
                # snapshot and gathering peer lookup errors. Other loads use two barriers:
                #   1. After rank 0's actual download — others wait so they see
                #      a complete cache before resolving.
                #   2. After non-zero ranks' cache-hit path resolution — keeps
                #      ranks aligned before subsequent collective ops below.
                distributed = dist.is_initialized() and dist.get_world_size() > 1
                if distributed and strict_flat_export:
                    checkpoint_path = _download_pinned_hf_snapshot(checkpoint_path, with_root_config=with_root_config)
                elif distributed:
                    if dist.get_rank() == 0:
                        checkpoint_path = _download_hf_checkpoint(checkpoint_path, with_root_config=with_root_config)
                    dist.barrier()
                    if dist.get_rank() != 0:
                        checkpoint_path = _download_hf_checkpoint(checkpoint_path, with_root_config=with_root_config)
                    dist.barrier()
                else:
                    checkpoint_path = _download_hf_checkpoint(checkpoint_path, with_root_config=with_root_config)
                backend_args = None
                log.info(
                    "No local/S3 safetensors found; falling back to Hugging Face checkpoint "
                    f"{original_checkpoint_path} -> {checkpoint_path}",
                    rank0_only=False,
                )
                safetensors_files = (
                    load_on_rank_zero(lambda: _list_safetensors_files(checkpoint_path, backend_args))
                    if self.replica_group is not None
                    else _list_safetensors_files(checkpoint_path, backend_args)
                )
            elif list_error is not None:
                raise list_error

        if not safetensors_files:
            raise FileNotFoundError(f"No .safetensors files found in checkpoint path: {checkpoint_path}")

        # Read from the same resolved root as the shards. All shard ranks check the same metadata.
        def root_text(filename: str) -> str | None:
            def read() -> str | None:
                path = easy_io.join_path(checkpoint_path, filename, backend_args=backend_args)
                if not easy_io.exists(path, backend_args=backend_args):
                    return None
                return easy_io.get_text(path, backend_args=backend_args)

            return load_on_rank_zero(read, group=self.group) if self.world_size > 1 else read()

        if validate_config is not None:
            config = root_text("config.json")
            if config is not None:
                validate_config(json.loads(config))

        self.tensor_shards = {} if strict_flat_export else None
        index_text = root_text(_ROOT_INDEX_FILENAME) if strict_flat_export else None
        self.weight_map = _flat_weight_map(index_text, checkpoint_path) if index_text is not None else None

        # Each cache can list the same shards in a different order. Rank assignment uses the list index.
        if strict_flat_export and self.world_size > 1:
            safetensors_files.sort()

        load_errors: list[str] = []
        for file_idx, file_path in enumerate(safetensors_files):
            file_rank = file_idx % self.world_size
            if self.rank == file_rank:
                receiving = self.replica_group is not None and dist.get_rank(self.replica_group) != 0
                action = "Receiving replicated" if receiving else "Loading"
                log.info(f"{action} safetensors file: {file_path}", rank0_only=False)

                # Download the file
                def read_file() -> dict[str, torch.Tensor]:
                    # Only the reader initializes storage credentials; failures propagate to all replicas.
                    full_path = easy_io.join_path(checkpoint_path, file_path, backend_args=backend_args)
                    return load_safetensors(easy_io.get(full_path, backend_args=backend_args))  # values: [*shape]

                try:
                    state_dict = (
                        load_on_rank_zero(read_file, group=self.replica_group)
                        if self.replica_group is not None
                        else read_file()
                    )
                except Exception as error:
                    if self.replica_group is None:
                        raise
                    load_errors.append(f"{file_path}: {error}")
                    continue
                for name, tensor in state_dict.items():
                    if index is not None:
                        canonical_name = index.key_map.get(name)
                        if canonical_name is None:
                            # Not in the root index (e.g. DiT weights sharing
                            # the shard file) — never load it.
                            continue
                        name = canonical_name
                    # Otherwise names are stored RAW here; per-checkpoint name
                    # conversion (see _make_name_converter / the
                    # convert_weight_from_*_hf functions) is applied later
                    # by the caller after broadcast.
                    weights_of_ckpt_names.add(name)
                    if self.tensor_shards is not None:
                        self.tensor_shards.setdefault(name, []).append(file_path)
                    rank_tensors[name] = tensor.to(device=loading_device)
                    rank_tensor_metadata[name] = (
                        list(tensor.shape),
                        self.DTYPE_TO_INT.get(tensor.dtype, 0),
                    )

        if self.replica_group is not None:
            # Every shard rank participates, including ranks with no assigned file. Replicas received
            # the same errors above, so each shard group raises before entering tensor broadcasts.
            errors_by_rank: list[list[str]] = [[] for _ in range(self.world_size)]
            if self.group is not None:
                dist.all_gather_object(errors_by_rank, load_errors, group=self.group)
            else:
                errors_by_rank = [load_errors]
            failures = [error for errors in errors_by_rank for error in errors]
            if failures:
                raise RuntimeError(f"Reasoner checkpoint download failed: {failures[0]}")
        return rank_tensors, rank_tensor_metadata, weights_of_ckpt_names

    def gather_tensor_names_and_build_mapping(
        self, weights_of_ckpt_names: set[str], rank_tensors: dict[str, torch.Tensor]
    ) -> tuple[set[str], dict[str, int]]:
        """
        Gather all tensor names from all ranks and build a tensor-to-rank mapping.

        Args:
            weights_of_ckpt_names: Set of tensor names found by this rank.
            rank_tensors: Dict of tensors loaded by this rank.

        Returns:
            Tuple of (all_tensor_names, tensor_to_rank_map):
            - all_tensor_names: Set of all tensor names across all ranks.
            - tensor_to_rank_map: Dict mapping tensor names to the rank that loaded them.
        """
        if self.world_size > 1:
            # all_gather_object requires output list to be pre-initialized with world_size
            # Gather source files with the names so duplicates remain visible across ranks.
            local_names = self.tensor_shards if self.tensor_shards is not None else list(weights_of_ckpt_names)
            all_tensor_names_lists: list[list[str] | dict[str, list[str]] | None] = [None] * self.world_size
            dist.all_gather_object(all_tensor_names_lists, local_names, group=self.group)
            # Flatten the list and create a set
            all_tensor_names = set()
            if self.tensor_shards is not None:
                self.tensor_shards = {}
            for names_list in all_tensor_names_lists:
                if names_list is not None:
                    all_tensor_names.update(names_list)
                    if isinstance(names_list, dict) and self.tensor_shards is not None:
                        for name, files in names_list.items():
                            self.tensor_shards.setdefault(name, []).extend(files)

            # Build tensor-to-rank mapping: gather which rank has which tensors
            # Create a dict mapping tensor_name -> rank for this rank
            local_tensor_to_rank = {name: self.rank for name in rank_tensors.keys()}
            all_tensor_to_rank_dicts: list[dict[str, int] | None] = [None] * self.world_size
            dist.all_gather_object(all_tensor_to_rank_dicts, local_tensor_to_rank, group=self.group)

            # Merge all dicts into a global ``tensor_name -> rank`` map.
            # Duplicates aren't expected (each tensor lives in exactly one
            # file, which is owned by exactly one rank), but if they do
            # occur the lowest rank wins.
            tensor_to_rank_map = {}
            for rank_idx, tensor_dict in enumerate(all_tensor_to_rank_dicts):
                if tensor_dict is not None:
                    for tensor_name in tensor_dict:
                        if tensor_name not in tensor_to_rank_map:
                            tensor_to_rank_map[tensor_name] = rank_idx
        else:
            all_tensor_names = weights_of_ckpt_names
            tensor_to_rank_map = {name: 0 for name in rank_tensors.keys()}

        return all_tensor_names, tensor_to_rank_map

    def broadcast_tensor(
        self,
        name: str,
        tensor_rank: int,
        rank_tensors: dict[str, torch.Tensor],
        rank_tensor_metadata: dict[str, tuple[list, int]],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Broadcast a tensor from the rank that has it to all ranks.

        Args:
            name: Name of the tensor to broadcast.
            tensor_rank: Rank that has the tensor.
            rank_tensors: Dict of tensors loaded by this rank.
            rank_tensor_metadata: Dict of tensor metadata (shape, dtype) for this rank.
            device: Device to create tensors on.

        Returns:
            The broadcasted tensor (same on all ranks).
        """
        # Get tensor from the rank that has it
        if self.rank == tensor_rank:
            ckpt_tensor = rank_tensors[name]
            tensor_shape, tensor_dtype_int = rank_tensor_metadata[name]
            # Move tensor from CPU to GPU if needed (tensors are loaded to CPU to avoid OOM)
            ckpt_tensor = ckpt_tensor.to(device=device)
        else:
            ckpt_tensor = None
            tensor_shape = []
            tensor_dtype_int = 0

        # Broadcast tensor metadata (shape, dtype) from the rank that has it
        if self.world_size > 1:
            # Ensure all ranks participate in broadcast
            if self.rank == tensor_rank:
                shape_len = len(tensor_shape)
                shape_len_tensor = torch.tensor([shape_len], dtype=torch.long, device=device)
                shape_tensor = torch.tensor(tensor_shape, dtype=torch.long, device=device)
                dtype_int_tensor = torch.tensor([tensor_dtype_int], dtype=torch.long, device=device)
            else:
                shape_len_tensor = torch.zeros(1, dtype=torch.long, device=device)
                shape_tensor = None  # Will be created after knowing shape_len
                dtype_int_tensor = torch.zeros(1, dtype=torch.long, device=device)

            # Broadcast shape length first
            dist.broadcast(shape_len_tensor, group=self.group, group_src=tensor_rank)
            shape_len = shape_len_tensor.item()

            # Create shape_tensor with correct size for all ranks
            if self.rank != tensor_rank:
                shape_tensor = torch.zeros(shape_len, dtype=torch.long, device=device)

            # Broadcast shape values
            dist.broadcast(shape_tensor, group=self.group, group_src=tensor_rank)

            # Broadcast dtype
            dist.broadcast(dtype_int_tensor, group=self.group, group_src=tensor_rank)

            if self.rank != tensor_rank:
                tensor_shape = shape_tensor.cpu().tolist()
                tensor_dtype = self.INT_TO_DTYPE.get(dtype_int_tensor.item(), torch.float32)
                ckpt_tensor = torch.empty(tensor_shape, dtype=tensor_dtype, device=device)

            # Broadcast the actual tensor data
            dist.broadcast(ckpt_tensor, group=self.group, group_src=tensor_rank)

        # Ensure ckpt_tensor is not None
        if ckpt_tensor is None:
            raise ValueError(
                f"Failed to get tensor {name} on rank {self.rank}. "
                f"tensor_rank={tensor_rank}, world_size={self.world_size}, "
                f"group={self.group}"
            )

        return ckpt_tensor

    def iterate_tensors(
        self,
        all_tensor_names: set[str],
        tensor_to_rank_map: dict[str, int],
        rank_tensors: dict[str, torch.Tensor],
        rank_tensor_metadata: dict[str, tuple[list, int]],
        device: torch.device,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """
        Iterate over all tensors, broadcasting them as needed.

        Args:
            all_tensor_names: Set of all tensor names across all ranks.
            tensor_to_rank_map: Dict mapping tensor names to the rank that loaded them.
            rank_tensors: Dict of tensors loaded by this rank.
            rank_tensor_metadata: Dict of tensor metadata (shape, dtype) for this rank.
            device: Device to create tensors on.

        Yields:
            Tuple of (tensor_name, tensor) for each tensor.
        """
        for name in sorted(all_tensor_names):
            tensor_rank = tensor_to_rank_map.get(name)
            if tensor_rank is None:
                continue

            tensor = self.broadcast_tensor(name, tensor_rank, rank_tensors, rank_tensor_metadata, device)
            yield name, tensor


def convert_weight_from_qwen3_hf(
    tensor: torch.Tensor,
    name: str,
    parallel_dims: ParallelDims | None,
) -> tuple[str | None, torch.Tensor | None]:
    """Map Qwen3 VL / LLM HF weights to the Cosmos3 VFM layout and shard them.

    Two routing classes drive the sharding behavior:

    - ``"default"`` — sharded along dim 0 by FSDP on ``dp_shard_mesh``.  Used
      for embeddings, norms, attention/MLP projections, and (when EP is
      *off*) the fused ``mlp.experts.*`` tensors.
    - ``"moe"``     — only when ``parallel_dims.ep_enabled`` is True.  These
      are the fused expert tensors. They are transposed from the HF layout
      ``gate_up_proj [E,D,2I]`` / ``down_proj [E,I,D]`` into the model's
      output-first ``[E,2I,D]`` / ``[E,D,I]`` here, unconditionally rather than by
      shape, so square experts load correctly too. Dim 0 is then sharded by
      ``ep`` and dim 2 (input features) is FSDP-sharded by
      ``dp_shard_with_ep`` when FSDP is active, both axes from
      ``parallel_dims.moe_mesh``. Inference with FSDP disabled keeps the full
      input-feature dimension on each EP rank.

    Vision-tower keys (``model.visual.*``) and audio-understanding keys
    (``sound_und_model.*``) are intentionally dropped — the function returns
    ``(None, None)`` for them. Any key that matches no valid pattern raises
    :class:`ValueError`.

    Args:
        tensor: Raw HF tensor.
        name: HF parameter name (with ``model.`` / ``model.language_model.``
            prefix as it appears in the safetensors checkpoint).
        parallel_dims: Parallel dims; ``None`` skips sharding.

    Returns:
        Tuple ``(dest_name, sharded_tensor)`` in the Cosmos3 layout, or
        ``(None, None)`` if the tensor is intentionally discarded.
    """
    dest_name = name.replace("model.language_model.", "model.")

    uses_ep = parallel_dims is not None and parallel_dims.ep_enabled

    valid_patterns = {
        r"^lm_head\.weight$": "default",
        r"^model\.embed_tokens\.weight$": "default",
        r"^model\.norm\.weight$": "default",
        r"^model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight$": "default",
        r"^model\.layers\.(\d+)\.self_attn\.(q_norm|k_norm|v_norm)\.weight$": "default",
        r"^model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$": "default",
        r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$": "default",
        r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$": "moe" if uses_ep else "default",
        r"^model\.layers\.(\d+)\.mlp\.gate\.weight$": "default",
    }

    discarded_patterns = [
        r"^model\.visual\.",
        # MidTrain-1029 includes an audio-understanding encoder and projector;
        # this loader loads only the language backbone, so skip those weights.
        r"^sound_und_model\.",
    ]

    def _find_assigned_mesh_key(dest_name: str) -> str | None:
        for valid_pattern, mesh_key in valid_patterns.items():
            if re.search(valid_pattern, dest_name) is not None:
                return mesh_key

        for discarded_pattern in discarded_patterns:
            if re.search(discarded_pattern, dest_name) is not None:
                return None

        raise ValueError(f"Unexpected weight found in checkpoint: {dest_name}")

    assigned_mesh_key = _find_assigned_mesh_key(dest_name)
    if assigned_mesh_key is None:
        return None, None

    if assigned_mesh_key == "default":
        return dest_name, _shard_tensor_on_fsdp_mesh(tensor, parallel_dims)

    elif assigned_mesh_key == "moe":
        ep_rank, ep_size = _get_local_rank_and_size(parallel_dims.moe_mesh["ep"])
        fsdp_rank, fsdp_size = (
            _get_local_rank_and_size(parallel_dims.moe_mesh["dp_shard"]) if parallel_dims.dp_enabled else (0, 1)
        )
        tensor = tensor.mT  # HF [E,D,2I] / [E,I,D] -> output-first [E,2I,D] / [E,D,I]
        if tensor.shape[0] % ep_size != 0:
            raise ValueError(f"Shard shape {tensor.shape} is not divisible by ep_size {ep_size} on dim 0")
        shard = tensor.chunk(chunks=ep_size, dim=0)[ep_rank]  # [E/ep,N,K]
        # FSDP2 shards dim 2 as DTensor ``Shard`` does, so it need not divide evenly: ``torch.chunk``
        # pieces, the trailing ones shorter or empty.
        shard = _dtensor_shard_chunk(shard, fsdp_size, dim=2, index=fsdp_rank)  # [E/ep,N,K_local]
        return dest_name, shard.contiguous()  # [E/ep,N,K_local], output-first

    else:
        raise ValueError(f"Unexpected mesh key: {assigned_mesh_key}")


def _dtensor_shard_chunk(tensor: torch.Tensor, num_chunks: int, dim: int, index: int) -> torch.Tensor:
    """Rank ``index``'s piece of ``tensor`` under ``Shard(dim)`` over ``num_chunks`` ranks.

    DTensor (and FSDP2) split with ``torch.chunk``: pieces of ``ceil(size / num_chunks)``, so trailing
    ranks hold shorter pieces, or empty ones when ``torch.chunk`` returns fewer than ``num_chunks``.
    """
    chunks = tensor.chunk(chunks=num_chunks, dim=dim)
    return chunks[index] if index < len(chunks) else tensor.narrow(dim, 0, 0)


def convert_weight_from_nemotron_vl_hf(
    tensor: torch.Tensor,
    name: str,
    parallel_dims: ParallelDims | None,
) -> tuple[str | None, torch.Tensor | None]:
    """Map Nemotron VLM HF keys (56 hybrid blocks) to Cosmos3 VFM MoT keys (28 paired layers).

    The Nemotron 3 Dense VL checkpoint (NVIDIA-Nemotron-3-Dense-VL-2B-BF16-Alignment)
    uses a hybrid layout with 56 alternating attention and MLP blocks, where:

        - Even-indexed blocks (0, 2, 4, ...) contain attention (``mixer.q/k/v/o_proj``)
        - Odd-indexed blocks  (1, 3, 5, ...) contain MLP      (``mixer.up/down_proj``)
        - Each block has a ``norm.weight`` (pre-attention or post-attention layer norm)

    The MoT model uses a standard layout with 28 paired layers, each containing both
    attention and MLP sub-modules.

    Weight mapping (HF → MoT)::

        model.visual.*, model.projector.*, model.multi_modal_projector.*
            → skipped (vision weights, loaded separately)

        model.lm_head.weight / lm_head.weight → lm_head.weight
        model.language_model.embeddings.weight → model.embed_tokens.weight
        model.language_model.norm_f.weight     → model.norm.weight

        model.language_model.layers.{2i}.norm.weight
            → model.layers.{i}.input_layernorm.weight
        model.language_model.layers.{2i+1}.norm.weight
            → model.layers.{i}.post_attention_layernorm.weight

        model.language_model.layers.{2i}.mixer.{q,k,v,o}_proj.weight
            → model.layers.{i}.self_attn.{q,k,v,o}_proj.weight

        model.language_model.layers.{2i+1}.mixer.{up,down}_proj.weight
            → model.layers.{i}.mlp.{up,down}_proj.weight
    """
    if name.startswith("model.visual.") or name.startswith("model.projector."):
        return None, None
    if name.startswith("model.multi_modal_projector."):
        return None, None

    dest_name: str | None = None
    if name == "lm_head.weight" or name == "model.lm_head.weight":
        dest_name = "lm_head.weight"
    elif name == "model.language_model.embeddings.weight":
        dest_name = "model.embed_tokens.weight"
    elif name == "model.language_model.norm_f.weight":
        dest_name = "model.norm.weight"
    else:
        # Layer norm: even idx → pre-attention (input_layernorm), odd idx → post-attention
        m = re.match(r"model\.language_model\.layers\.(\d+)\.norm\.weight", name)
        if m is not None:
            idx = int(m.group(1))
            paired = idx // 2
            if idx % 2 == 0:
                dest_name = f"model.layers.{paired}.input_layernorm.weight"
            else:
                dest_name = f"model.layers.{paired}.post_attention_layernorm.weight"
        else:
            # Attention projections: must be at even indices
            m = re.match(
                r"model\.language_model\.layers\.(\d+)\.mixer\.(q_proj|k_proj|v_proj|o_proj)\.weight",
                name,
            )
            if m is not None:
                idx = int(m.group(1))
                if idx % 2 != 0:
                    raise ValueError(f"Expected attention block at even layer index, got {name}")
                paired = idx // 2
                dest_name = f"model.layers.{paired}.self_attn.{m.group(2)}.weight"
            else:
                # MLP projections: must be at odd indices
                m = re.match(
                    r"model\.language_model\.layers\.(\d+)\.mixer\.(up_proj|down_proj)\.weight",
                    name,
                )
                if m is not None:
                    idx = int(m.group(1))
                    if idx % 2 != 1:
                        raise ValueError(f"Expected MLP block at odd layer index, got {name}")
                    paired = idx // 2
                    dest_name = f"model.layers.{paired}.mlp.{m.group(2)}.weight"

    if dest_name is None:
        raise ValueError(f"Unexpected Nemotron checkpoint tensor: {name}")

    return dest_name, _shard_tensor_on_fsdp_mesh(tensor, parallel_dims)


def convert_weight_from_nemotron_llm_hf(
    tensor: torch.Tensor,
    name: str,
    parallel_dims: ParallelDims | None,
) -> tuple[str | None, torch.Tensor | None]:
    """Map Nemotron pure-LLM HF keys (CosmosNemotronForCausalLM) to MoT language model keys.

    The Nemotron 3 LLM checkpoint (NVIDIA-Nemotron-3-2B-BF16) uses a standard
    decoder-only layout with 28 layers, each containing attention and MLP. The key
    names are already close to the MoT model's expected layout, so most keys pass
    through with minimal renaming.

    Weight mapping (HF → MoT)::

        model.embeddings.weight → model.embed_tokens.weight
        lm_head.weight          → lm_head.weight
        model.norm.weight       → model.norm.weight

        model.layers.{i}.input_layernorm.weight          → (unchanged)
        model.layers.{i}.post_attention_layernorm.weight  → (unchanged)
        model.layers.{i}.self_attn.{q,k,v,o}_proj.weight → (unchanged)
        model.layers.{i}.mlp.{up,down}_proj.weight        → (unchanged)
    """
    if name == "model.embeddings.weight":
        dest_name = "model.embed_tokens.weight"
    elif name in ("lm_head.weight", "model.lm_head.weight"):
        dest_name = "lm_head.weight"
    elif name == "model.norm.weight":
        dest_name = "model.norm.weight"
    elif re.match(r"model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight", name):
        dest_name = name
    elif re.match(r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight", name):
        dest_name = name
    elif re.match(r"model\.layers\.\d+\.mlp\.(up_proj|down_proj)\.weight", name):
        dest_name = name
    else:
        raise ValueError(f"Unexpected Nemotron LLM checkpoint tensor: {name}")

    return dest_name, _shard_tensor_on_fsdp_mesh(tensor, parallel_dims)


def _shard_first_dim(tensor: torch.Tensor, world_size: int, rank: int) -> torch.Tensor:
    """Slice a tensor along dim 0 for FSDP sharding.

    Matches cosmos-rl weight_converter.py:71-79 semantics: even splits use
    tensor_split; uneven splits use ceil-divide with the last rank getting
    the remainder (may be smaller than average).  This layout must match
    FSDP2's local_view shape per rank — caller asserts shape equality.
    """
    tensor = tensor.contiguous()
    row_size = tensor.shape[0]
    if world_size == 1:
        return tensor
    if row_size % world_size == 0:
        return tensor.tensor_split(world_size, dim=0)[rank].contiguous()
    avg = (row_size + world_size - 1) // world_size
    start = rank * avg
    end = min(start + avg, row_size)
    return tensor[start:end].contiguous()


def detect_vlm_checkpoint_format(all_tensor_names: set[str]) -> str:
    """Detect the checkpoint family from its tensor key set.

    Detection rules (first match wins):

    - ``"nemotron_3_dense_vl"`` — any key shaped like
      ``model.language_model.layers.*.mixer.q_proj.*``.  This is the hybrid
      56-block layout where attention and MLP live in alternating blocks
      under ``mixer.``.
    - ``"nemotron_3_llm"`` — checkpoints that expose
      ``model.embeddings.weight`` (Nemotron's pure LLM key for the input
      embedding; Qwen3 uses ``model.embed_tokens.weight``).
    - ``"qwen3"`` — default; covers Qwen3 VL and Qwen3 LLM (dense and MoE).

    The resulting tag is consumed by :func:`load_language_model` to dispatch
    to the matching ``convert_weight_from_*_hf`` converter.
    """
    for n in all_tensor_names:
        if "model.language_model.layers." in n and ".mixer.q_proj" in n:
            return "nemotron_3_dense_vl"
    if "model.embeddings.weight" in all_tensor_names:
        return "nemotron_3_llm"
    return "qwen3"


def load_language_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    credential_path: str | None,
    parallel_dims: ParallelDims | None,
    checkpoint_format: str | None = None,
) -> set[str]:
    """
    Universal language model loading function using SafeTensors (.safetensors) format.
    Handles key remapping for "model.language_model." -> "model." by default.

    Args:
        model: The language model to load weights into.
        checkpoint_path: Path to checkpoint containing .safetensors files. Local
            paths and S3 URIs are tried first; if no safetensors are found,
            explicit ``hf://org/model`` Hub URIs and bare ``org/model`` repo IDs
            fall back to Hugging Face.
        credential_path: Path to S3 credentials, or None for local/HF.
        parallel_dims: ParallelDims object to use for parallel loading.
            If None, the loading is done in a single rank.
        checkpoint_format: ``"qwen3"``, ``"nemotron_3_dense_vl"``, ``"nemotron_3_llm"``, or None to auto-detect.

    Returns:
        Set of model state-dict keys successfully loaded from the checkpoint.
    """
    if not INTERNAL:
        from cosmos_framework.checkpoint.loading import download_checkpoint, sanitize_uri

        checkpoint_path = download_checkpoint(sanitize_uri(checkpoint_path))


    start_time = time.time()
    log.info(f"load_language_model: loading weights from {checkpoint_path}")

    lm_state_dict = {}
    for name, tensor in model.state_dict().items():
        # Remove the original module (torch compiled module) and checkpoint wrapped module prefixes.
        final_name = name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
        lm_state_dict[final_name] = tensor

    # Initialize multi-rank weight loader
    loader = MultiRankCheckpointLoader(
        _get_dp_shard_mesh(parallel_dims),
        dp_replicate_mesh=parallel_dims.dp_replicate_mesh if parallel_dims is not None else None,
    )

    # Step 1: Load files in parallel
    rank_tensors, rank_tensor_metadata, weights_of_ckpt_names = loader.load_files_parallel(
        checkpoint_path=checkpoint_path,
        credential_path=credential_path,
        loading_device="cpu",
    )

    # Step 2: Gather tensor names and build mapping
    all_tensor_names, tensor_to_rank_map = loader.gather_tensor_names_and_build_mapping(
        weights_of_ckpt_names, rank_tensors
    )

    resolved_format = checkpoint_format or detect_vlm_checkpoint_format(all_tensor_names)
    log.info(f"Language model checkpoint format: {resolved_format}", rank0_only=False)

    # Step 3: Process each tensor
    keys_loaded = set()
    for name, tensor in loader.iterate_tensors(
        all_tensor_names,
        tensor_to_rank_map,
        rank_tensors,
        rank_tensor_metadata,
        device="cuda",
    ):
        if resolved_format == "nemotron_3_dense_vl":
            dest_name, dest_weight = convert_weight_from_nemotron_vl_hf(
                tensor=tensor,
                name=name,
                parallel_dims=parallel_dims,
            )
        elif resolved_format == "nemotron_3_llm":
            dest_name, dest_weight = convert_weight_from_nemotron_llm_hf(
                tensor=tensor,
                name=name,
                parallel_dims=parallel_dims,
            )
        elif resolved_format == "qwen3":
            dest_name, dest_weight = convert_weight_from_qwen3_hf(
                tensor=tensor,
                name=name,
                parallel_dims=parallel_dims,
            )
        else:
            raise ValueError(f"Unexpected checkpoint format: {resolved_format}")

        if dest_name is None:
            # This is due to the visual weights of VLM models.
            continue

        # If the weight is not found in the language model's state dict, then the weight is
        # unexpected. The unexpected weights should be from the visual part of the VLM (already
        # handled by the previous check). All weights in the language part should be used by
        # the Cosmos3 VFM.
        if dest_name not in lm_state_dict:
            raise ValueError(
                f"Unexpected weight found in checkpoint: {name}, "
                f"language model's corresponding weight {dest_name} not found."
            )

        target_tensor = lm_state_dict[dest_name]
        is_dist_tensor = isinstance(target_tensor, DTensor)
        local_view = target_tensor.to_local() if is_dist_tensor else target_tensor
        dest_weight = match_expert_layout(dest_name, dest_weight, local_view)  # HF experts are [E,D,2I] / [E,I,D]

        if dest_weight.device != local_view.device:
            dest_weight = dest_weight.to(local_view.device)

        assert local_view.shape == dest_weight.shape, (
            f"Shape mismatch: {local_view.shape} != {dest_weight.shape} "
            f"for {dest_name} with original shape {target_tensor.shape}"
        )
        with torch.no_grad():
            local_view.data.copy_(dest_weight)

        keys_loaded.add(dest_name)

    keys_missing = set(lm_state_dict.keys()) - keys_loaded

    # Tied-embedding fix-up.  HF Qwen3-VL 2B/4B safetensors set
    # `tie_word_embeddings=True` and omit `lm_head.weight` from the
    # checkpoint (it's redundant with `embed_tokens.weight`).  In Cosmos3,
    # the language model is constructed on the meta device — where HF's
    # `post_init()` ties `lm_head.weight` to `embed_tokens.weight` — but
    # `to_empty(device='cuda')` then allocates fresh CUDA tensors for
    # every parameter, breaking that sharing.  `init_weights()` randomly
    # inits both independently.  Without a fix-up, this loader would then
    # populate `embed_tokens.weight` from disk while leaving
    # `lm_head.weight` at its random init, so any downstream consumer of
    # `lm_head` (text-token CE loss during training, the reasoner AR
    # loop in `OmniMoTModel.generate_reasoner_text`) would see pure-noise
    # logits.  We therefore copy `embed_tokens.weight` -> `lm_head.weight`
    # whenever (a) the config flags tied embeddings AND (b) the
    # checkpoint did not contain `lm_head.weight`.  Note this is a
    # one-shot data copy (not Parameter-level tying); callers that need
    # continued tying through training must additionally re-tie at the
    # Parameter level, which is fragile under FSDP and outside this
    # loader's scope.

    tie_embeddings = getattr(model.config, "tie_word_embeddings", False)
    if tie_embeddings:
        assert "lm_head.weight" in keys_missing, (
            f"lm_head.weight is found in the checkpoint but tie_word_embeddings is True"
        )
    else:
        assert "lm_head.weight" not in keys_missing, (
            f"lm_head.weight is not found in the checkpoint but tie_word_embeddings is False"
        )

    if tie_embeddings:
        # The `*ForCausalLM` classes in
        # `projects/cosmos3/cosmos3/models/mot/unified_mot.py` override
        # `get_input_embeddings` (canonical HF idiom) to return the inner
        # `model.embed_tokens`, so this call returns a real `nn.Embedding`
        # rather than raising `NotImplementedError`.
        embed = model.get_input_embeddings()
        head = model.lm_head
        if embed is None or head is None:
            raise ValueError(
                "Tied-embedding fix-up: could not locate input embeddings or lm_head; "
                "lm_head.weight may remain at random init and downstream text logits "
                "will be garbage."
            )
        with torch.no_grad():
            head.weight.data.copy_(embed.weight.data)
        log.info(
            "Copied embed_tokens.weight -> lm_head.weight "
            "(tie_word_embeddings=True; lm_head.weight missing from checkpoint)."
        )
        keys_missing.remove("lm_head.weight")

    # Perform more error checking to ensure the checkpoint is valid. If the keys are missing,
    # then the missing keys should be from the generation pathway. All keys from the
    # understanding pathway must be present in the checkpoint. Additionally, for 2B and 4B
    # dense Qwen VLMs, the `lm_head.weight` key is not present in the checkpoint. For these
    # models, the input embedding and generation layer share the same params due to
    # `tie_word_embeddings` being set to True in the configs. For the 0.6B LLM, 8B and 32B dense
    # VLMs, and the 30B and 235B MoE VLMs, the `lm_head.weight` key is present in the
    # checkpoint.
    # Keys that are expected to be absent from the HF backbone checkpoint:
    # - "_moe_gen": generation-pathway parameters, initialised by init_moe()
    # - "k_norm_und_for_gen": new und-K normalisation for gen cross-attention,
    #   only present when use_und_k_norm_for_gen=True; always init'd from scratch
    real_keys_missing = {k for k in keys_missing if "_moe_gen" not in k and "k_norm_und_for_gen" not in k}
    if real_keys_missing:
        raise ValueError(
            f"load_language_model: {len(real_keys_missing)} required model "
            f"parameter(s) not found in checkpoint '{checkpoint_path}'. "
            f"First up to 10: {sorted(real_keys_missing)[:10]}"
        )

    log.info(
        f"load_language_model: successfully loaded {len(keys_loaded)} tensors "
        f"from {checkpoint_path} in {time.time() - start_time:.1f}s"
    )
    return keys_loaded


def load_vlm_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    credential_path: str | None,
    parallel_dims: ParallelDims | None,
    skip_patterns: list[str] | None = None,
    optional_missing_patterns: list[str] | None = None,
    validate_config: Callable[[Any], None] | None = None,
    strict_flat_export: bool = False,
) -> set[str]:
    """Load safetensors into an HF VLM or a compatible state-dict module.

    Local paths and S3 URIs are tried first; if no safetensors are found,
    explicit ``hf://org/model`` Hub URIs and bare ``org/model`` repo IDs fall
    back to Hugging Face.

    Local directories in the indexed-snapshot layout (see
    :func:`_detect_indexed_snapshot`) take a dedicated branch: only the
    root-index keys are read from the subdir shard files, remapped to canonical
    model keys (:func:`convert_key_from_cosmos3_edge_index`), and verified for
    completeness in both directions; the vision-shard content hash is checked
    first (:func:`_verify_edge_vision_shard_hash`).

    The destination may mix FSDP-managed ``DTensor`` parameters with regular
    replicated parameters. Checkpoint tensors are sharded only for ``DTensor``
    targets; regular targets receive the full tensor on every rank. This lets a
    frozen modality module kept outside FSDP reuse the same distributed I/O.

    ``skip_patterns`` are regexes applied to the resolved model key
    (post-name_converter). A matching checkpoint tensor is not copied, and a
    matching model key may also be absent from the checkpoint.

    ``optional_missing_patterns`` only relaxes the Phase-6 completeness
    check. A matching tensor is still copied and reported in ``keys_loaded``
    when present; only its absence from the checkpoint is tolerated. This is
    suitable for newly added modules that should resume when their weights
    exist while remaining compatible with older checkpoints.

    Cosmos-rl-style universal loader — no per-family hand-coded key mapping.
    Resolves the FSDP shard sub-group via :func:`_get_dp_shard_mesh`, which
    reads ``parallel_dims.dp_shard_mesh`` (the 1-D ``dp_shard`` sub-mesh
    populated by ``ParallelDims.build_meshes()``).  ``cp`` and ``cfgp`` live
    in their own overlay meshes and do NOT participate in checkpoint sharding.

    Preconditions:
    - Any FSDP-managed destination parameters have already been parallelized;
      regular replicated parameters are also supported.
    - For a VLM with tied embeddings, ``HFModel.tie_embeddings()`` has been
      called first so ``lm_head.weight`` / ``embed_tokens.weight`` share storage.
    - When ``parallel_dims`` is provided AND ``parallel_dims.dp_shard > 1``,
      ``parallel_dims.build_meshes()`` MUST have been called by the caller.
      Otherwise ``dp_shard_mesh`` returns None and the loader silently falls
      back to single-rank loading — every rank reads every file and slices
      locally, which is correct for ``dp_shard <= 1`` but a silent perf /
      correctness regression for FSDP runs.  Pass ``parallel_dims=None``
      explicitly for the single-process / unit-test fallback.

    Args:
        model: Destination module whose state dict receives checkpoint tensors.
        checkpoint_path: Local, S3/GCS, or Hugging Face checkpoint path.
        credential_path: Optional credentials for an object-store checkpoint.
        parallel_dims: Distributed layout, or ``None`` for single-process loading.
        skip_patterns: Optional regexes for model keys that must not be loaded
            even when present and may be absent.
        optional_missing_patterns: Optional regexes for model keys that are
            loaded normally when present but may be absent.
        validate_config: Optional check for the resolved export's parsed ``config.json``.
        strict_flat_export: Verify unique sources, index membership and full shapes for flat exports.

    MoE VLMs (Qwen3-VL-30B-A3B, Qwen3-VL-235B-A22B) are supported: their fused
    ``mlp.experts.{gate_up_proj,down_proj}`` tensors carry the expert count on
    dim 0, which is the axis FSDP shards, so they flow through the same dim-0
    slicing as dense weights. Under expert parallelism they live on the expert
    mesh instead and are sliced by their own placements.

    Raises:
        ValueError: when the checkpoint is missing a required model parameter.

    Returns:
        Set of model state-dict keys successfully loaded from the checkpoint.
    """
    start_time = time.time()
    log.info(f"Loading VLM weights in safetensors format from: {checkpoint_path}")

    # Phase 1: canonical model state dict with compile/FSDP wrapper prefixes stripped.
    vlm_state_dict = {
        name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", ""): tensor
        for name, tensor in model.state_dict().items()
    }

    # Phase 2+3: suffix-lookup table + name converter.
    hf_conv_map = getattr(model, "_checkpoint_conversion_mapping", None)
    name_converter = _make_name_converter(
        vlm_state_dict,
        hf_conv_map=hf_conv_map if hf_conv_map else None,
    )

    # Phase 4: MoE fused expert tensors are sharded by the dense dim-0 rule
    # below (dim 0 is the expert axis); logged so an expert shape mismatch can
    # be attributed to the MoE layout.
    if _is_moe_vlm(model):
        log.info("load_vlm_model: MoE VLM detected; fused expert tensors are sharded on dim 0 (expert axis)")

    # Indexed-snapshot detection (nvidia/Cosmos3-Edge layout).  Every other
    # layout returns None and takes the existing flat-glob path unchanged.
    indexed = _detect_indexed_snapshot(checkpoint_path)
    if indexed is not None:
        log.info(
            f"load_vlm_model: indexed snapshot detected at {checkpoint_path} "
            f"({len(indexed.key_map)} root-index keys in {len(indexed.files)} subdir shard files)"
        )
        _verify_edge_vision_shard_hash(checkpoint_path, indexed.files)

    # FUTURE: to re-enable FSDP-2 CPU offload, detect CPU local_views via
    # ``sample.device.type == "cpu"``, force the loader to single-rank (None
    # instead of _get_dp_shard_mesh), and pin ``target_device`` to ``"cpu"``.
    loader = MultiRankCheckpointLoader(_get_dp_shard_mesh(parallel_dims))
    rank_tensors, rank_tensor_meta, ckpt_names = loader.load_files_parallel(
        checkpoint_path=checkpoint_path,
        credential_path=credential_path if credential_path else "",
        loading_device="cpu",
        index=indexed,
        validate_config=validate_config,
        strict_flat_export=strict_flat_export and indexed is None,
    )
    all_tensor_names, tensor_to_rank = loader.gather_tensor_names_and_build_mapping(
        ckpt_names,
        rank_tensors,
    )

    # Phase 5: per-tensor copy.  Skip patterns match the MODEL key (post-
    # name_converter), not the raw ckpt key — this matches cosmos-rl's
    # semantics and avoids fragility with prefix variations.  The same
    # compiled list drives Phase-5 skip and Phase-6 tolerance.
    compiled_skip_patterns = [re.compile(p) for p in (skip_patterns or [])]
    compiled_optional_missing_patterns = [re.compile(p) for p in (optional_missing_patterns or [])]
    if strict_flat_export and indexed is None:
        assert loader.tensor_shards is not None
        sources: dict[str, str] = {}
        for name in sorted(all_tensor_names.union(loader.weight_map or {})):
            dest = name_converter(name)
            if dest not in vlm_state_dict or any(p.fullmatch(dest) for p in compiled_skip_patterns):
                continue
            files = loader.tensor_shards.get(name, [])
            if len(files) > 1:
                raise ValueError(f"Duplicate tensor {name!r} in shards {files}")
            if dest in sources:
                raise ValueError(f"Both {sources[dest]!r} and {name!r} map to {dest!r}")
            sources[dest] = name
            if loader.weight_map is not None and files != [loader.weight_map.get(name)]:
                raise ValueError(
                    f"Found {name!r} in {files}, but {_ROOT_INDEX_FILENAME} specifies {loader.weight_map.get(name)!r}"
                )
    keys_loaded: set[str] = set()
    skipped_model_keys: set[str] = set()
    unexpected_index_keys: set[str] = set()
    validate_source = getattr(model, "validate_checkpoint_tensor", None)

    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve the FSDP shard axis.
    dp_shard_mesh = _get_dp_shard_mesh(parallel_dims)
    if dp_shard_mesh is not None:
        shard_rank = dp_shard_mesh.get_local_rank()
        shard_size = dp_shard_mesh.size()
    else:
        shard_rank = 0
        shard_size = 1

    for ckpt_name, tensor in loader.iterate_tensors(
        all_tensor_names,
        tensor_to_rank,
        rank_tensors,
        rank_tensor_meta,
        device=target_device,
    ):
        # Indexed snapshots arrive pre-remapped to canonical model keys (see
        # load_files_parallel) — the suffix converter must not touch them.
        dest_name = ckpt_name if indexed is not None else name_converter(ckpt_name)

        if any(p.fullmatch(dest_name) for p in compiled_skip_patterns):
            skipped_model_keys.add(dest_name)
            continue

        if dest_name not in vlm_state_dict:
            if indexed is not None:
                # Root-index keys must land on model keys — fail loudly below.
                unexpected_index_keys.add(dest_name)
            continue  # extra checkpoint key — ignore (flat layouts only)

        # copy_ converts to the destination dtype. Check source invariants before that can lose information.
        if callable(validate_source):
            validate_source(dest_name, tensor)
        target = vlm_state_dict[dest_name]
        is_dtensor = isinstance(target, DTensor)
        local_view = target.to_local() if is_dtensor else target
        tensor = match_expert_layout(dest_name, tensor, target)  # HF experts are [E,D,2I] / [E,I,D]
        if strict_flat_export and tensor.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {dest_name}: checkpoint={tuple(tensor.shape)}, model={tuple(target.shape)}"
            )

        # Slice with the FSDP (shard_rank, shard_size), not loader.rank/world_size.
        # FSDP-managed parameters expose DTensor local views and therefore need
        # the checkpoint tensor sliced to this rank. Modules deliberately kept
        # outside FSDP (for example a frozen modality encoder) remain regular,
        # replicated tensors and must receive the complete checkpoint tensor on
        # every rank. Expert-parallel experts are sharded on their own meshes
        # (EP on dim 0, expert FSDP on dim 2), so their slice follows the target's
        # placements; every rank already holds the full tensor, so this takes no
        # collective.
        if not is_dtensor:
            shard = tensor
        elif "ep" in (target.device_mesh.mesh_dim_names or ()):
            # Compare the full shapes first: slices of a wrongly shaped tensor can match on some ranks only,
            # and those ranks would go on to wait for peers that already failed.
            if tensor.shape != target.shape:
                raise ValueError(
                    f"Shape mismatch for {dest_name}: checkpoint={tuple(tensor.shape)}, model={tuple(target.shape)}"
                )
            shard = distribute_tensor(tensor, target.device_mesh, target.placements, src_data_rank=None).to_local()
        else:
            shard = _shard_first_dim(tensor, shard_size, shard_rank)
        if shard.device != local_view.device:
            shard = shard.to(local_view.device)

        if shard.shape != local_view.shape:
            raise ValueError(
                f"Shape mismatch for {dest_name}: local_view={tuple(local_view.shape)}, shard={tuple(shard.shape)}"
            )
        with torch.no_grad():
            local_view.data.copy_(shard)
        keys_loaded.add(dest_name)

    # Indexed snapshots: every root-index key must have been consumed — loaded
    # or intentionally skipped; anything else means the remap and the model
    # disagree.
    if indexed is not None:
        if unexpected_index_keys:
            raise ValueError(
                f"load_vlm_model: {len(unexpected_index_keys)} root-index key(s) "
                f"mapped to model keys that do not exist in the model state dict "
                f"for '{checkpoint_path}'. First up to 10: {sorted(unexpected_index_keys)[:10]}"
            )
        unconsumed = {
            raw_key
            for raw_key, dest_key in indexed.key_map.items()
            if dest_key not in keys_loaded and dest_key not in skipped_model_keys
        }
        if unconsumed:
            # weight_map named a shard file that doesn't actually contain the key.
            raise ValueError(
                f"load_vlm_model: {len(unconsumed)} root-index key(s) never found "
                f"in their shard files for '{checkpoint_path}'. First up to 10: "
                f"{sorted(unconsumed)[:10]}"
            )

    # Phase 6: completeness check with tied-embedding AND skip-list tolerance.
    missing = set(vlm_state_dict) - keys_loaded - skipped_model_keys

    # Also tolerate missing model keys that match a skip pattern directly —
    # handles the case where the ckpt doesn't contain the key at all, so the
    # Phase 5 loop never saw it and skipped_model_keys didn't accumulate it.
    missing = {k for k in missing if not any(p.fullmatch(k) for p in compiled_skip_patterns)}
    missing = {k for k in missing if not any(p.fullmatch(k) for p in compiled_optional_missing_patterns)}
    tie = getattr(model.config, "tie_word_embeddings", False)
    real_missing = {k for k in missing if not (tie and "lm_head.weight" in k)}
    if real_missing:
        raise ValueError(
            f"load_vlm_model: {len(real_missing)} required model parameter(s) "
            f"not found in checkpoint '{checkpoint_path}'. First up to 10: "
            f"{sorted(real_missing)[:10]}"
        )
    # Direct tensor copies bypass nn.Module's state-dict hooks. Let each state owner
    # validate its loaded values after the complete checkpoint has been copied.
    for module in model.modules():
        validate_checkpoint = getattr(module, "validate_loaded_checkpoint", None)
        if callable(validate_checkpoint):
            validate_checkpoint()
    log.info(
        f"load_vlm_model: loaded {len(keys_loaded)} tensors from {checkpoint_path} in {time.time() - start_time:.1f}s"
    )
    return keys_loaded


def load_vfm_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    credential_path: str | None,
    parallel_dims: ParallelDims | None,
    skip_patterns: list[str] | None = None,
) -> set[str]:
    r"""Load a complete Cosmos3 VFM checkpoint (safetensors) into a Cosmos3VFMNetwork.

    Loads the *entire* state of a
    :class:`~projects.cosmos3.cosmos3.models.mot.cosmos3_vfm_network.Cosmos3VFMNetwork`
    in one shot:

    - the language tower (``language_model.*``), which carries the
      reasoner pathway (und weights), the generator pathway
      (``_moe_gen``-suffixed weights), the text head
      (``language_model.lm_head.*``) and — for Qwen3-VL-based variants —
      the visual encoder (ViT) under ``language_model.visual.*``;
    - the VFM-specific top-level parameters: ``time_embedder.*``,
      ``vae2llm.*`` / ``llm2vae.*``, plus the optional action heads
      (``action2llm.*`` / ``llm2action.*`` and, when configured,
      ``action_modality_embed``) and sound heads (``sound2llm.*`` /
      ``llm2sound.*`` / ``sound_modality_embed``).

    Checkpoint keys are interpreted in the **native VFM state-dict
    format** — i.e. exactly ``vfm_network.state_dict().keys()`` after
    stripping the ``_orig_mod.`` (``torch.compile``) and
    ``_checkpoint_wrapped_module.`` (activation-checkpoint wrapper)
    prefixes from the model side.  An additional leading
    ``model.net.`` on the *checkpoint* side is also stripped: that is the
    prefix produced when the checkpoint was exported via
    ``Cosmos3OmniModel.from_pretrained_dcp`` 's HF-non-diffusers branch,
    where ``get_model_state_dict`` is called on the outer
    ``Cosmos3OmniModel`` (``.model`` → ``OmniMoTModel``; ``.net`` →
    ``Cosmos3VFMNetwork``).  No HF→VFM key remapping is performed (no
    ``model.language_model. → model.`` rename, no per-family converter
    dispatch); the canonical layout (after both strips) is e.g.

      - ``language_model.model.embed_tokens.weight``
      - ``language_model.lm_head.weight``
      - ``language_model.model.layers.0.self_attn.q_proj.weight``
      - ``language_model.model.layers.0.self_attn.q_proj_moe_gen.weight``
      - ``language_model.visual.blocks.0.weight`` (Qwen3-VL ViT)
      - ``vae2llm.weight`` / ``llm2vae.bias`` / ``time_embedder.mlp.0.weight``
      - ``action2llm.fc.weight`` / ``action_modality_embed`` (the latter when
        ``action_gen=True`` and ``enable_action_modality_embedding=True``)
      - ``sound2llm.weight`` / ``sound_modality_embed`` (when
        ``sound_gen=True``)

    This is the layout produced by exporting the trained Cosmos3 VFM
    via DCP → safetensors.  HF-native LLM/VLM checkpoints (which lack
    the ``language_model.`` prefix and may need per-family key
    conversion) are **not** handled here — use
    :func:`load_language_model` for the language tower in that case.

    Preconditions (mirror :func:`load_language_model` /
    :func:`load_vlm_model`):

    - ``parallelize()`` has been called on the network so distributed
      parameters carry their final DTensor placements;
    - tied embeddings, if any, have been bound at the parameter level
      before this function (the loader's tied-``lm_head`` fix-up only
      copies *data*, not Parameter identity).
    - ``parallel_dims.build_meshes()`` has been called when
      ``parallel_dims`` is non-None and ``dp_shard > 1``; otherwise
      ``dp_shard_mesh`` returns None and every rank reads every file.
      Local sharding always follows the target parameter's placements.

    Skip + tolerance semantics:

    - ``skip_patterns`` is a list of regex patterns, fullmatched against
      the resolved model state-dict key (after stripping wrapper
      prefixes).  Phase-5 skips any model key matched by any pattern;
      Phase-6's completeness check tolerates missing model keys matched
      by any pattern.  Same semantics as
      :func:`load_vlm_model.skip_patterns` — use this to overlay a
      partial checkpoint, e.g. when warm-starting from a checkpoint
      that has only the language tower and you want to keep the
      freshly-init'd VFM heads (pass ``r"^(time_embedder|vae2llm|llm2vae|"``
      ``r"action[^.]*|llm2action|sound[^.]*|llm2sound)\..*"``).
    - Missing model keys whose name contains ``_moe_gen`` are silently
      tolerated regardless of ``skip_patterns`` — they are populated
      downstream by
      :meth:`Qwen3VLTextForCausalLM.init_moe` after weights are loaded
      from the und pathway (mirrors :func:`load_language_model`).
      Exception: ``text_value_scale_moe_gen.*`` keys are validated up
      front by :func:`validate_text_value_scale_keys` and require an
      explicit ``skip_patterns`` entry when warm-starting from an
      unscaled donor.
    - Tied-``lm_head`` fix-up is also identical: when
      ``model.language_model.config.tie_word_embeddings=True`` and
      ``language_model.lm_head.weight`` is absent from the checkpoint,
      the loader copies ``language_model.model.embed_tokens.weight``
      into ``language_model.lm_head.weight`` after load.  This is a
      one-shot data copy; callers that need *continued* tying through
      training must re-tie at the Parameter level after load (fragile
      under FSDP — outside this function's scope).

    Extra checkpoint keys (present on disk but absent from
    ``vfm_state_dict``) are silently ignored, matching
    :func:`load_vlm_model`.  This keeps the loader composable with
    superset checkpoints.

    Note on MoE: both the understanding and ``_moe_gen`` expert towers
    follow their target DTensor placements. EP shards the expert axis
    (dim 0), and expert FSDP, when enabled, shards dim 2: the input features
    of the output-first ``gate_up_proj [E, 2I, D]`` and ``down_proj [E, D, I]``,
    which keeps each expert's gate and up rows together. Dense parameters
    retain their ordinary FSDP layout; replicated parameters and buffers
    receive the complete checkpoint tensor.

    Args:
        model: A ``Cosmos3VFMNetwork`` (typically wrapped in FSDP).
            The function reads ``model.state_dict()`` and copies the
            checkpoint into matching slots; DTensor parameters receive
            the local shard selected by their device mesh and placements.
        checkpoint_path: Directory containing one or more
            ``*.safetensors`` shards.  May be a local path or an
            ``s3://`` / ``gs://`` URI (routed via ``easy_io``).
        credential_path: Path to S3/GCS credential file, or ``None``
            for local filesystem.
        parallel_dims: ``ParallelDims`` instance, or ``None`` for the
            single-rank I/O fallback. When non-None and ``dp_shard > 1``,
            the caller must have called ``parallel_dims.build_meshes()``
            first to distribute file reads and broadcast tensors across
            the FSDP group. This I/O group does not determine parameter
            sharding; each target tensor's placements do.
        skip_patterns: Optional list of regex patterns matched
            (``re.fullmatch``) against the resolved model state-dict
            key.  See "Skip + tolerance semantics" above.

    Returns:
        Set of model state-dict keys that were loaded from the
        checkpoint (post wrapper-prefix stripping).  Skipped keys and
        tolerated-missing keys (``_moe_gen`` / tied ``lm_head``) are
        not included.

    Raises:
        ValueError: when one or more required model parameters
            (i.e. not skipped, not ``_moe_gen``, not tied ``lm_head``)
            are missing from the checkpoint (lists up to the first 10
            missing keys), or when ``validate_text_value_scale_keys``
            detects a text-value scale mismatch or legacy generator text
            RMSNorm keys.
    """
    start_time = time.time()
    log.info(f"Loading VFM weights in safetensors format from: {checkpoint_path}")

    # Phase 1: canonical model state dict with compile/FSDP wrapper prefixes stripped.
    vfm_state_dict = {_hf_parameter_name(name): tensor for name, tensor in model.state_dict().items()}

    # FUTURE: to re-enable FSDP-2 CPU offload, detect CPU local_views via
    # ``sample.device.type == "cpu"``, force the loader to single-rank (None
    # instead of _get_dp_shard_mesh), and pin ``target_device`` to ``"cpu"``.
    loader = MultiRankCheckpointLoader(_get_dp_shard_mesh(parallel_dims))
    rank_tensors, rank_tensor_meta, ckpt_names = loader.load_files_parallel(
        checkpoint_path=checkpoint_path,
        credential_path=credential_path if credential_path else "",
        loading_device="cpu",
    )
    all_tensor_names, tensor_to_rank = loader.gather_tensor_names_and_build_mapping(
        ckpt_names,
        rank_tensors,
    )

    # Skip patterns are fullmatched against the RESOLVED model key (post
    # wrapper-prefix stripping).  The same compiled list drives Phase-5
    # skip and Phase-6 tolerance.
    compiled_skip_patterns = [re.compile(p) for p in (skip_patterns or [])]

    # Validate text value scaling compatibility before copying any weights,
    # matching the DCP load planner so a mode mismatch (e.g. exp vs linear) or
    # missing scale tensors cannot silently slip through the _moe_gen tolerance.
    ignored_branch_prefixes = (
        "model.net_ema.",
        "model.net_teacher.",
        "model.net_fake_score.",
        "net_ema.",
        "net_teacher.",
        "net_fake_score.",
    )
    # Native VFM-format: ckpt key == resolved model key.  Strip the
    # same wrapper prefixes from the ckpt side so a checkpoint
    # exported pre-unwrap still resolves cleanly.
    #
    # In addition, strip a leading ``model.net.`` from the ckpt side
    # when present.  That prefix is produced by exporting through
    # ``Cosmos3OmniModel.from_pretrained_dcp`` 's HF-non-diffusers
    # branch, which calls ``get_model_state_dict(model)`` where
    # ``model`` is the OUTER ``Cosmos3OmniModel`` (``model.model`` →
    # ``OmniMoTModel``; ``.net`` → ``Cosmos3VFMNetwork``).  Our caller
    # passes a ``Cosmos3VFMNetwork`` directly, so its state-dict keys
    # start at ``language_model.* / time_embedder.* / vae2llm.* / …``
    # — i.e. the checkpoint carries an extra ``model.net.`` that has
    # to come off for ``dest_name`` lookup to hit ``vfm_state_dict``.
    # Done as a ``removeprefix`` (not ``replace``) so the strip only
    # fires at position 0; a nested ``.../model.net/...`` substring
    # somewhere deep in a key (e.g. inside an LM submodule name) is
    # left alone.
    resolved_keys = {
        name: unwrapped.removeprefix("model.net.")
        for name in all_tensor_names
        if not (unwrapped := _hf_parameter_name(name)).startswith(ignored_branch_prefixes)
    }
    skipped_scale_keys = {
        key
        for key in vfm_state_dict
        if TEXT_VALUE_SCALE_PREFIX in key and any(p.fullmatch(key) for p in compiled_skip_patterns)
    }
    legacy_mode_keys = validate_text_value_scale_keys(resolved_keys.values(), vfm_state_dict.keys(), skipped_scale_keys)

    keys_loaded: set[str] = set()
    skipped_model_keys: set[str] = set()

    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    for ckpt_name, tensor in loader.iterate_tensors(
        all_tensor_names,
        tensor_to_rank,
        rank_tensors,
        rank_tensor_meta,
        device=target_device,
    ):
        dest_name = resolved_keys.get(ckpt_name)
        if dest_name is None:
            continue  # Unselected sibling branch.

        if any(p.fullmatch(dest_name) for p in compiled_skip_patterns):
            skipped_model_keys.add(dest_name)
            continue

        if dest_name not in vfm_state_dict:
            continue  # extra checkpoint key — ignore (matches load_vlm_model)

        target = vfm_state_dict[dest_name]  # [*global_shape]
        tensor = match_expert_layout(dest_name, tensor, target)  # exports predating output-first experts
        if isinstance(target, DTensor):
            local_view = target.to_local()  # [*local_shape]
            # The I/O group has already supplied the full tensor on every rank.
            # Use the target's actual EP/FSDP placements without another collective.
            shard = distribute_tensor(
                tensor, target.device_mesh, target.placements, src_data_rank=None
            ).to_local()  # [*local_shape]
        else:
            local_view = target  # [*global_shape]
            shard = tensor  # [*global_shape], replicated parameters and buffers
        if shard.device != local_view.device:
            shard = shard.to(local_view.device)  # [*local_shape]

        if shard.shape != local_view.shape:
            raise ValueError(
                f"Shape mismatch for {dest_name}: local_view={tuple(local_view.shape)}, shard={tuple(shard.shape)}"
            )
        with torch.no_grad():
            local_view.data.copy_(shard)
        keys_loaded.add(dest_name)

    # Phase 6: completeness check with tied-embedding, _moe_gen, and
    # skip-list tolerance.  Order of tolerance:
    #   1. Drop keys directly skipped during Phase 5.
    #   2. Drop keys never seen but matching skip_patterns (i.e. the
    #      caller declared them absent on purpose).
    #   3. Drop _moe_gen.* keys (init_moe will populate them from the
    #      und pathway after load — same contract as load_language_model).
    #   4. Drop language_model.lm_head.weight when tied-embeddings is
    #      set on the language_model config and embed_tokens was loaded;
    #      then perform the data-copy fix-up so AR generation works.
    # init_moe cannot reconstruct saved text gains. Only legacy checkpoints can omit the mode marker.
    missing = set(vfm_state_dict) - keys_loaded - skipped_model_keys - legacy_mode_keys
    missing = {k for k in missing if not any(p.fullmatch(k) for p in compiled_skip_patterns)}
    missing = {k for k in missing if "_moe_gen" not in k or TEXT_VALUE_SCALE_PREFIX in k}

    language_model = getattr(model, "language_model", None)
    tie = bool(getattr(getattr(language_model, "config", None), "tie_word_embeddings", False))
    lm_head_key = "language_model.lm_head.weight"
    embed_key = "language_model.model.embed_tokens.weight"
    if tie and lm_head_key in missing and embed_key in keys_loaded:
        embed = language_model.get_input_embeddings() if language_model is not None else None
        head = getattr(language_model, "lm_head", None)
        if embed is None or head is None:
            raise ValueError(
                "load_vfm_model tied-embedding fix-up: could not locate input "
                "embeddings or lm_head on language_model; lm_head.weight may "
                "remain at random init and downstream text logits will be garbage."
            )
        with torch.no_grad():
            head.weight.data.copy_(embed.weight.data)
        log.info(
            "load_vfm_model: copied embed_tokens.weight -> lm_head.weight "
            "(tie_word_embeddings=True; lm_head.weight missing from checkpoint)."
        )
        missing.discard(lm_head_key)

    if missing:
        sample = sorted(missing)[:10]
        raise ValueError(
            f"load_vfm_model: {len(missing)} required model parameter(s) not "
            f"found in checkpoint '{checkpoint_path}'. First up to 10: {sample}"
        )

    log.info(
        f"load_vfm_model: loaded {len(keys_loaded)} tensors from {checkpoint_path} in {time.time() - start_time:.1f}s"
    )
    return keys_loaded


# Defined in hf_vlm_rules (light, shared with callers that bring their own loader); former private name.
_tensor_names_to_skip_for = tensor_names_to_skip_for


def load_weights(
    self,
    checkpoint_path: str,
    credential_path: str | None = None,
    parallel_dims: ParallelDims | None = None,
    extra_skip_patterns: list[str] | None = None,
) -> set[str]:
    # fmt: off
    r"""Load weights from a HF model directory (safetensors format).

        Dispatches on model type:
        - VLM (vision_config present): ``load_vlm_model`` (universal
          suffix-lookup loader inherited from the legacy VLM path; dense and
          MoE VLMs both supported).
        - LLM (no vision_config): ``load_language_model`` — handles VFM-specific
          per-family key remapping for Qwen3 / Nemotron (unchanged from today).

        Must be called AFTER ``parallelize()`` so parameters are DTensors with
        CUDA local views.  For tied-embedding models, ``tie_embeddings()`` must
        be called between ``parallelize()`` and this function.

        Args:
            checkpoint_path: Path to a directory containing .safetensors files.
                Local paths and S3 URIs are tried first; if no safetensors are
                found, explicit ``hf://org/model`` Hub URIs and bare
                ``org/model`` repo IDs fall back to Hugging Face.
            credential_path: S3 credential file, or None for local/HF.
            parallel_dims: ``ParallelDims`` instance (from
                ``projects.cosmos3.cosmos3.utils.parallelism``).  The loader uses
                it via :func:`~projects.cosmos3.cosmos3.models.utils.safetensors_loader._get_dp_shard_mesh`
                to obtain the 1-D ``dp_shard`` sub-mesh (or None when
                ``dp_shard <= 1``) for striping checkpoint reads across
                FSDP shard ranks.  When non-None, the caller MUST have
                called ``parallel_dims.build_meshes()`` first — neither
                this method nor ``load_vlm_model`` re-checks this.  Pass
                ``parallel_dims=None`` for the single-rank fallback used
                by single-process / non-distributed runs.
            extra_skip_patterns: Optional list of regex patterns appended to
                the model-type fixed list returned by
                :func:`_tensor_names_to_skip_for` and forwarded as the unified
                ``skip_patterns`` kwarg of ``load_vlm_model``.  Use when
                overlaying an LLM-only checkpoint onto a VLM model (e.g. swapping
                the language tower while preserving visual + projector params)
                — pass patterns like ``r"model\.visual\."`` so those keys are
                skipped during the overlay.  Only takes effect on the VLM
                dispatch path; ignored when the model is a pure LLM (no
                ``vision_config``).

        Returns:
            Set of model state-dict keys that were loaded from the checkpoint.
        """
    # fmt: on
    # VLMs and native text models whose checkpoints keep their own state-dict layout use the
    # generic state-dict loader; other LLMs go through the Qwen3 weight conversion.
    is_vlm = getattr(self.hf_config, "vision_config", None) is not None
    if is_vlm:
        merged_skip_patterns = _tensor_names_to_skip_for(self.hf_config.model_type) + (extra_skip_patterns or [])
        loader_kwargs = {}
        if self.sound_und:
            # The standalone artifact is authoritative for the encoder, so
            # a bundled copy must never overwrite it. Projector weights do
            # resume when present, while legacy/base VLM checkpoints that
            # predate the audio pathway remain valid.
            merged_skip_patterns.append(r"^sound_und_model\.encoder\..+$")
            loader_kwargs["optional_missing_patterns"] = [r"^sound_und_model\.projector\..+$"]
        keys_loaded = load_vlm_model(
            model=self.model,
            checkpoint_path=checkpoint_path,
            credential_path=credential_path,
            parallel_dims=parallel_dims,
            skip_patterns=merged_skip_patterns,
            **loader_kwargs,
        )
    else:
        keys_loaded = load_language_model(
            model=self.model,
            checkpoint_path=checkpoint_path,
            credential_path=credential_path if credential_path else "",
            parallel_dims=parallel_dims,
        )
    log.info(f"HFModel: weights loaded from {checkpoint_path} ({len(keys_loaded)} keys)")
    return keys_loaded


# -----------------------------------------------------------------------------
# HF export: the export/gather/write/upload implementation of callbacks/hf_export.py (OWNERSHIP_MAP M-2.14,
# RF-056 MR-O2 Q-125). The thin callback keeps the lifecycle hooks and delegates to these functions, which take
# the callback instance as ``self``.
# -----------------------------------------------------------------------------


def _hf_parameter_name(name: str) -> str:
    """Remove complete compile/checkpoint wrapper segments, including at the end."""
    return ".".join(part for part in name.split(".") if part not in {"_orig_mod", "_checkpoint_wrapped_module"})


def _lora_merge_plan(network: torch.nn.Module) -> tuple[dict[str, LoraInjectedLinear], set[str]]:
    # Inspect every path before named_parameters() deduplicates shared weights.
    # A plain path and an adapted path (or two distinct adapters) cannot share a
    # single dense export weight: their effective weights may differ. Repeated
    # aliases of the same LoRA module are safe, as are ordinary non-LoRA ties.
    lora_owners = {
        f"{name}.weight" if name else "weight": module
        for name, module in network.named_modules(remove_duplicate=False)
        if isinstance(module, LoraInjectedLinear)
    }
    aliases: dict[int, list[str]] = {id(module.weight): [] for module in lora_owners.values()}
    if aliases:
        for name, parameter in network.named_parameters(remove_duplicate=False):
            if id(parameter) in aliases:
                aliases[id(parameter)].append(name)
        ambiguous = [
            sorted(names)
            for names in aliases.values()
            if any(name not in lora_owners for name in names) or len({id(lora_owners[name]) for name in names}) > 1
        ]
        if ambiguous:
            # This topology-only preflight runs on every rank before any tensor
            # all-gather, so rejection does not leave peers waiting in a gather.
            raise ValueError(f"Cannot export ambiguous shared LoRA base weights: {sorted(ambiguous)}")

    merges: dict[str, LoraInjectedLinear] = {}
    adapter_keys: set[str] = set()
    for name, module in network.named_modules():
        if isinstance(module, LoraInjectedLinear):
            prefix = _hf_parameter_name(name)
            prefix = f"{prefix}." if prefix else ""
            weight_name = f"{prefix}weight"
            if weight_name in merges:
                raise ValueError(f"Multiple LoRA modules map to HF parameter {weight_name!r}")
            merges[weight_name] = module
            adapter_keys.update((f"{prefix}lora_A.weight", f"{prefix}lora_B.weight"))
    return merges, adapter_keys


def _gather_full(parameter: torch.Tensor) -> torch.Tensor:
    if isinstance(parameter, torch.distributed.tensor.DTensor):
        parameter = parameter.full_tensor()
    return parameter.detach()


def _upload_folder_to_s3(local_folder: str, bucket: str, s3_prefix: str, credential_path: str) -> None:
    """Upload every file under *local_folder* to ``s3://{bucket}/{s3_prefix}/...``.

    Uses the i4 ``easy_io`` S3 backend (Boto3Backend), which reads credentials from
    *credential_path*.  Files are uploaded as streaming transfers via boto3's
    ``upload_file()`` — the full shard is never loaded into memory.
    """
    from cosmos_framework.runtime.io import easy_io

    backend = easy_io.get_file_backend(
        backend_args={
            "backend": "s3",
            "s3_credential_path": credential_path,
            "path_mapping": None,
        }
    )
    for root, _, files in os.walk(local_folder):
        for fname in sorted(files):
            local_path = os.path.join(root, fname)
            rel = os.path.relpath(local_path, local_folder)
            s3_path = f"s3://{bucket}/{s3_prefix}/{rel}"
            # Stream the local file through the backend's upload path.
            backend.copyfile_from_local(local_path, s3_path)
            log.info(f"[HFExportCallback] Uploaded {local_path} → {s3_path}")


def _gather_weights(self, model: Any) -> tuple[list[dict[str, torch.Tensor]], dict[str, str], int]:
    # fmt: off
    """Iterate model parameters, all-gather DTensor shards, and build CPU chunks.

        Must be called on **all ranks**. Only rank 0 populates the returned
        ``cpu_chunks`` and ``manifest``; other ranks return empty structures but still
        participate in the distributed all-gathers.

        LoRA updates are merged into detached export tensors. Adapter parameters
        are gathered immediately after their base weight on every rank and are
        omitted from the dense HF checkpoint. Live training weights stay intact.

        Returns:
            cpu_chunks:  List of ``{weight_name: cpu_tensor}`` dicts, one per shard file.
            manifest:    Mapping of ``weight_name → shard_filename``.
            total_size:  Total byte count of all exported tensors (for the index JSON).
        """
    # fmt: on
    cpu_chunks: list[dict[str, torch.Tensor]] = []
    manifest: dict[str, str] = {}
    current_chunk: dict[str, torch.Tensor] = {}
    current_chunk_bytes: int = 0
    total_size: int = 0
    file_idx: int = 0

    network = model.model.model
    merges, adapter_keys = _lora_merge_plan(network)
    merged_names: set[str] = set()
    exported_names: set[str] = set()
    duplicate_names: set[str] = set()
    transpose_experts = True

    def append(name: str, tensor: torch.Tensor) -> None:
        nonlocal current_chunk, current_chunk_bytes, total_size, file_idx
        if name in exported_names:
            duplicate_names.add(name)
        exported_names.add(name)
        tensor_bytes = tensor.element_size() * tensor.numel()

        # Flush the current chunk when the shard size limit would be exceeded.
        # current_chunk_bytes is tracked on ALL ranks so shard boundaries are
        # consistent (the shard_name written into manifest must agree everywhere).
        if current_chunk_bytes + tensor_bytes > self._MAX_SHARD_BYTES and current_chunk_bytes > 0:
            if is_rank0():
                cpu_chunks.append(current_chunk)
                current_chunk = {}
            file_idx += 1
            current_chunk_bytes = 0

        shard_name = f"{file_idx:05d}.safetensors"
        if is_rank0():
            # CPU parameters also need independent storage: the background
            # writer must not observe subsequent optimizer updates.
            current_chunk[name] = tensor.to(device="cpu", copy=True)
            manifest[name] = shard_name
            total_size += tensor_bytes
        current_chunk_bytes += tensor_bytes

    for name, param in network.named_parameters():
        # Phase 2+: HFModel initialises _model via AutoModelForImageTextToText /
        # AutoModelForCausalLM, so parameter names are HF-native and match the
        # safetensors checkpoint keys loaded by _load_vlm_weights().
        #
        # MoE note: expert modules store stacked expert weights output-dimension first —
        # gate_up_proj: [E, 2F, H], down_proj: [E, H, F] — while HF checkpoints use the
        # grouped layout [E, H, 2F] / [E, F, H], so they are transposed below.  No
        # per-expert fan-out is needed.  (The legacy Phase 0 path stored tensors in a transposed internal
        # format [E, 2F, H] under the name "gate_and_up_projs" and required
        # weight_mapper.policy_map_local_key_for_export_tensor() to transpose back on
        # export.  Phase 2 uses HFModel and has no such internal reformat.)
        #
        # torch.compile and gradient-checkpointing wrappers inject prefixes into
        # named_parameters() output.  Strip them so exported keys are HF-native,
        # matching what HFModel._load_vlm_weights() does for the in-memory state dict.
        name = _hf_parameter_name(name)
        if name in adapter_keys:
            continue  # Already gathered at this adapter's base weight.

        # Gather across FSDP / TP / CP ranks (collective — all ranks must call).
        param = _gather_full(param)
        if name in merges:
            module = merges[name]
            lora_a = _gather_full(module.lora_A.weight)
            lora_b = _gather_full(module.lora_B.weight)
            param = module.merged_weight(param, lora_a, lora_b, dtype=self._export_dtype)
            merged_names.add(name)
        elif self._export_dtype is not None:
            param = param.to(dtype=self._export_dtype)
        if transpose_experts and is_expert_weight(name, param):
            param = param.mT.contiguous()  # [E,2F,H] -> [E,H,2F], [E,H,F] -> [E,F,H]
        append(name, param)

    # Replicated persistent buffers retain their dtype. Non-persistent buffers (statistics, RoPE tables) are not exported.
    for module_name, module in network.named_modules():
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer is not None and buffer_name not in module._non_persistent_buffers_set:
                append(_hf_parameter_name(f"{module_name}.{buffer_name}" if module_name else buffer_name), buffer)

    # After all collectives, ensure every planned merge was exported and
    # normalized names stayed unambiguous. Keep this check on every rank.
    missing_merges = merges.keys() - merged_names
    if missing_merges or duplicate_names:
        raise ValueError(
            "Cannot export an unambiguous dense HF checkpoint: "
            f"unmerged LoRA weights={sorted(missing_merges)}, duplicate keys={sorted(duplicate_names)}"
        )

    # Flush the final (possibly partial) chunk.
    if current_chunk_bytes > 0 and is_rank0() and current_chunk:
        cpu_chunks.append(current_chunk)

    return cpu_chunks, manifest, total_size


def _save_and_upload(
    self,
    cpu_chunks: list[dict[str, torch.Tensor]],
    manifest: dict[str, str],
    total_size: int,
    hf_config: Any,
    model_name_or_path: str,
    output_dir: str,
    iteration: int,
) -> None:
    # fmt: off
    """Write safetensors shards, HF config, tokenizer; upload to S3 / HF Hub.

        Runs on rank 0 inside a background thread.  Any exception is stored in
        ``self._worker_exception`` so the main thread can re-raise it.
        """
    # fmt: on
    try:
        self._do_save_and_upload(cpu_chunks, manifest, total_size, hf_config, model_name_or_path, output_dir, iteration)
    except Exception as exc:
        log.error(
            "[HFExportCallback] Export worker for iter %d raised an exception: %s",
            iteration,
            exc,
            exc_info=True,
        )
        self._worker_exception = exc


def _do_save_and_upload(
    self,
    cpu_chunks: list[dict[str, torch.Tensor]],
    manifest: dict[str, str],
    total_size: int,
    hf_config: Any,
    model_name_or_path: str,
    output_dir: str,
    iteration: int,
) -> None:
    # fmt: off
    """Core export logic (called from the background thread via ``_save_and_upload``).

        Error handling is tiered:
        - Steps 1-4 (shards, index JSON, HF config, source-model file copy): any exception
          propagates to the outer ``_save_and_upload`` wrapper so the main thread is notified.
          A failed file copy leaves the checkpoint unusable for trust_remote_code models, so
          it is treated as a hard failure like the shard writes.
        - Steps 5-7 (tokenizer, generation_config, S3 upload, HF Hub upload): failures are
          treated as soft warnings.  The tokenizer and generation config are best-effort; upload
          failures do not invalidate the local safetensors export, so an outage must not abort
          training.
        """
    # fmt: on
    hf_cfg = self.config.checkpoint.hf_export
    os.makedirs(output_dir, exist_ok=True)
    log.info(f"[HFExportCallback] Writing iter {iteration} export to {output_dir}")

    # 1. Safetensors shards — one file per chunk (ordered by file_idx).
    #    Each chunk is cleared after writing so its tensors can be GC'd
    #    incrementally rather than being held until the whole loop completes.
    for i in range(len(cpu_chunks)):
        chunk = cpu_chunks[i]
        shard_path = os.path.join(output_dir, f"{i:05d}.safetensors")
        _safetensors_save_file(chunk, shard_path)
        log.info(f"[HFExportCallback] Wrote {shard_path}")
        cpu_chunks[i] = {}  # release tensor references for GC

    # 2. model.safetensors.index.json
    #    total_size is pre-computed in _gather_weights to avoid needing chunks here.
    index_json = {"metadata": {"total_size": total_size}, "weight_map": manifest}
    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    with open(index_path, "w") as fh:
        json.dump(index_json, fh, indent=4)

    # 3. HuggingFace model config.
    hf_config.save_pretrained(output_dir)

    # 4. Copy missing .py/.json files for trust_remote_code models.
    #    Only applicable when model_name_or_path is a local directory.
    #    The full directory layout is preserved so nested packages referenced by
    #    auto_map are included (mirroring convert_checkpoint.py's copytree approach).
    #    Files already present in the export dir (e.g., config.json written by
    #    hf_config.save_pretrained) are never overwritten.
    #    HARD failure: a broken copy leaves the checkpoint unloadable, so any I/O error
    #    propagates to the background-worker wrapper (same as shard writes).
    #    Native-format snapshots (e.g. nvidia/Cosmos3-Edge, model_type
    #    "cosmos3_edge") ship no remote-code .py files — nothing to copy is
    #    normal; the export loads through the framework-registered classes.
    if model_name_or_path and os.path.isdir(model_name_or_path):
        real_src = os.path.realpath(model_name_or_path)
        real_out = os.path.realpath(output_dir)
        copied = []
        for root, dirs, files in os.walk(real_src):
            real_root = os.path.realpath(root)
            # Prune any subtree that is, leads to, or is inside output_dir.
            # This prevents recursing into previously written export dirs when
            # output_dir (or a parent of it) lives inside model_name_or_path.
            dirs[:] = [
                d
                for d in dirs
                if not (
                    (p := os.path.realpath(os.path.join(real_root, d))) == real_out
                    or p.startswith(real_out + os.sep)
                    or real_out.startswith(p + os.sep)
                )
            ]
            if real_root == real_out or real_root.startswith(real_out + os.sep):
                continue
            rel_dir = os.path.relpath(real_root, real_src)
            for fname in files:
                if not (fname.endswith(".py") or fname.endswith(".json")):
                    continue
                src = os.path.join(real_root, fname)
                dst_dir = output_dir if rel_dir == "." else os.path.join(output_dir, rel_dir)
                dst = os.path.join(dst_dir, fname)
                if not os.path.exists(dst):
                    os.makedirs(dst_dir, exist_ok=True)
                    shutil.copy2(src, dst)
                    copied.append(os.path.join(rel_dir, fname) if rel_dir != "." else fname)
        if copied:
            log.info(f"[HFExportCallback] Copied missing files from source model: {copied}")
        else:
            log.info(
                "[HFExportCallback] No missing .py/.json files to copy from source model "
                "(expected for native-format snapshots, which ship no remote code)."
            )

    # 5. Tokenizer (best-effort — may fail for custom / gated models).
    if AutoTokenizer is not None and model_name_or_path:
        try:
            tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
            tok.save_pretrained(output_dir)
        except Exception as exc:
            log.warning(f"[HFExportCallback] Tokenizer save skipped: {exc}")

    # 6. Generation config (best-effort — not all models expose one).
    if GenerationConfig is not None and model_name_or_path:
        try:
            gen_cfg = GenerationConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
            gen_cfg.save_pretrained(output_dir)
        except Exception as exc:
            log.warning(f"[HFExportCallback] generation_config save skipped: {exc}")

    # 7. S3 upload — soft failure: local export is intact regardless of upload outcome.
    obj_store = hf_cfg.upload_to_object_store
    if obj_store.enabled:
        s3_prefix = f"{self.config.job.path}/hf_exports/iter_{iteration:09d}"
        try:
            _upload_folder_to_s3(output_dir, obj_store.bucket, s3_prefix, obj_store.credentials)
            log.info(f"[HFExportCallback] S3 upload done: s3://{obj_store.bucket}/{s3_prefix}")
        except Exception as exc:
            # Intentionally soft: an upload outage must not crash training.
            log.warning(f"[HFExportCallback] S3 upload failed (local export intact): {exc}")

    # 8. HuggingFace Hub upload — soft failure: see comment above.
    if hf_cfg.hf_repo_id:
        self._upload_to_hf_hub(output_dir, hf_cfg.hf_repo_id)

    log.info(f"[HFExportCallback] Export complete for iter {iteration}.")


def _upload_to_hf_hub(output_dir: str, repo_id: str, max_retries: int = 3) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        log.warning("[HFExportCallback] huggingface_hub not installed; skipping HF Hub upload.")
        return

    api = HfApi()
    for attempt in range(1, max_retries + 1):
        try:
            api.create_repo(repo_id=repo_id, exist_ok=True)
            break
        except Exception as exc:
            log.warning(f"[HFExportCallback] create_repo attempt {attempt}/{max_retries} failed: {exc}")
            if attempt == max_retries:
                log.warning(
                    f"[HFExportCallback] Could not create HF Hub repo '{repo_id}' after "
                    f"{max_retries} attempts; skipping upload."
                )
                return

    for attempt in range(1, max_retries + 1):
        try:
            api.upload_folder(
                folder_path=output_dir,
                repo_id=repo_id,
                commit_message=f"Upload checkpoint from {os.path.basename(output_dir)}",
            )
            log.info(f"[HFExportCallback] Uploaded to HF Hub: {repo_id}")
            return
        except Exception as exc:
            log.warning(f"[HFExportCallback] HF Hub upload attempt {attempt}/{max_retries} failed: {exc}")

    log.warning(f"[HFExportCallback] All {max_retries} HF Hub upload attempts failed for {repo_id}.")


if __name__ == "__main__":
    """
    Usage:
    PYTHONPATH=. python3 projects/cosmos3/vlm/utils/pretrained_models_downloader.py
    """
    cache_dir = maybe_download_model(  # noqa: F821
        "eagle_er_qwen3_1p7b_siglip_400m", "credentials/s3_training.secret", "bucket"
    )
    print(f"Downloaded to {cache_dir}")
