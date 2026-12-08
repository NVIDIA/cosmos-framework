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

"""Tokenizer-local VLMEvalKit integration for online VQA monitoring."""

from __future__ import annotations

import ast
import base64
import builtins
import dis
import fcntl
import hashlib
import importlib.util
import inspect
import io
import json
import logging
import marshal
import math
import multiprocessing
import os
import re
import stat
import string
import subprocess
import sys
import tempfile
import time
import tokenize
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from functools import wraps
from pathlib import Path
from types import CodeType, ModuleType, SimpleNamespace
from typing import Any, ParamSpec, TypeVar

import numpy as np
import torch

from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video
from cosmos_framework.data.tokenizer.visual.media_budget import (
    PREDECODED_VIDEO_LAYOUT_KEY,
    allocate_integer_row_budget,
    canonicalize_predecoded_video_layout,
    normalize_predecoded_video_tensor,
    resize_predecoded_video_tensor,
    resolve_predecoded_video_frame_size,
)
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    build_signemo_framewise_video_prompt_layout_from_timestamps,
    calculate_pooled_patch_count,
    expand_frame_patch_features_for_image_encoding,
    process_image,
    subsample_framewise_sparse_video_to_token_budget_with_indices,
)
from cosmos_framework.data.tokenizer.visual.text_prompt import (
    VQA_THINKING_MODE_OFF,
    normalize_vqa_thinking_mode,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.runtime.backends.precision import model_compute_autocast

VLMEVAL_ONLINE_DEFAULT_METRIC_PREFIX = "val_und/vlmeval"
VLMEVAL_ONLINE_DEFAULT_MODEL_NAME = "uniae_online"
VLMEVAL_ONLINE_DEFAULT_ANSWER_POSTPROCESS = "cosmos_reason2"
VLMEVAL_ONLINE_DEFAULT_THINKING_MODE = VQA_THINKING_MODE_OFF
VLMEVAL_ONLINE_VIDEO_SAMPLING_FRAME_INDICES = "frame_indices"
VLMEVAL_ONLINE_VIDEO_SAMPLING_S4_PLAIN_VIDEO = "s4_plain_video"
VLMEVAL_ONLINE_VIDEO_SAMPLING_MODES = {
    VLMEVAL_ONLINE_VIDEO_SAMPLING_FRAME_INDICES,
    VLMEVAL_ONLINE_VIDEO_SAMPLING_S4_PLAIN_VIDEO,
}
_VLMEVAL_NUMERIC_METRIC_STRING_PATTERN: re.Pattern[str] = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_VLMEVAL_IMAGE_PLACEHOLDER = "<image>"
_VLMEVAL_VIDEO_PLACEHOLDER = "<video>"
_VLMEVAL_EMPTY_PREDICTION_CELL = " "
_VLMEVAL_PANDAS_NA_LIKE_PREDICTIONS = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
)

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _preserve_multiprocessing_start_method(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Restore process-wide multiprocessing state changed by third-party VLMEval imports."""

    @wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        original_start_method = multiprocessing.get_start_method(allow_none=True)
        try:
            return function(*args, **kwargs)
        finally:
            current_start_method = multiprocessing.get_start_method(allow_none=True)
            if current_start_method != original_start_method:
                multiprocessing.set_start_method(original_start_method, force=True)
                restored_start_method = multiprocessing.get_start_method(allow_none=True)
                if restored_start_method != original_start_method:
                    raise RuntimeError(
                        "VLMEval changed the process multiprocessing start method and it could not be restored: "
                        f"expected={original_start_method!r}, observed={restored_start_method!r}."
                    )

    return wrapped


_VLMEVAL_NATIVE_PERCENT_DATASETS = frozenset({"DocVQA", "DocVQA_VAL", "InfoVQA", "InfoVQA_VAL"})
VLMEVAL_ONLINE_TERMINAL_SPECIAL_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "</s>",
    "<eos>",
)
COSMOS_REASON_CUSTOM_PROMPT_DATASETS = ("BlinkSpatial", "BlinkDepth", "RealWorldQA", "MMBench")
COSMOS_REASON_DATASET_PROMPT_DATASETS = (
    "SparBench",
    "EgoPlanBench2",
    "CVBench",
    "EmbSpatialBench",
    "RoboSpatialHome",
    "RefSpatial",
    "SATBench",
    "Where2Place",
    "CosmosERQA",
    "TemporalLocalization",
    "AETCBench",
    "VANTAGE_SOT",
    "MetropolisEventVerification",
    "MetropolisVQA",
    "VANTAGE_VQA",
    "CountBenchQA",
    "AVSpecialOODReasoningBench",
)
COSMOS_REASON_RAW_MATH_PROMPT_DATASETS = ("MathVision", "MathVerse")
COSMOS_REASON_RAW_OPEN_PROMPT_DATASETS = ("IFBench",)
COSMOS_REASON_SINGLE_WORD_VQA_DATASETS = (
    "OCRVQA",
    "TextVQA",
    "ChartQA",
    "DocVQA",
    "InfoVQA",
    "OCRBench",
    "DUDE",
    "SLIDEVQA",
    "GQA",
    "MMLongBench_DOC",
)
COSMOS_REASON_RAW_VQA_DATASETS = ("Omni3D", "Astro2D", "Metropolis2D", "Metropolis2DGrounding")
_VLMEVAL_OBJECT_SYNC_GROUP: Any | None = None
_VLMEVAL_OBJECT_SYNC_GROUP_WORLD_SIZE: int | None = None
_VLMEVAL_OBJECT_SYNC_TIMEOUT = timedelta(hours=6)
_VLMEVAL_IMAGE_STAGE_LOCK_TIMEOUT_SECONDS = 900.0
_VLMEVAL_VIDEO_STAGE_LOCK_TIMEOUT_SECONDS = 900.0
_VLMEVAL_PREPARED_DATASET_CACHE_VERSION = 3
_VLMEVAL_SUBSET_MANIFEST_VERSION = 2
_VLMEVAL_MEDIA_MANIFEST_VERSION = 1
_VLMEVAL_PREPARED_DATASET_CACHE_DIRNAME = "prepared_datasets"
_VLMEVAL_PREPARED_DATASET_METADATA_PREFIX = "metadata."
_VLMEVAL_PREPARED_DATASET_METADATA_SUFFIX = ".json"
_VLMEVAL_PREPARED_DATASET_DATA_PREFIX = "dataset."
_VLMEVAL_PREPARED_DATASET_DATA_SUFFIX = ".parquet"
_VLMEVAL_PREPARED_DATASET_MAX_METADATA_BYTES = 16 * 1024 * 1024
_VLMEVAL_PREPARED_DATASET_MAX_DATA_BYTES = 2 * 1024 * 1024 * 1024
_VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY = "__cosmos_cache_type__"
_VLMEVAL_PREPARED_DATASET_ENCODED_ROW_COLUMN = "__cosmos_cache_encoded_row__"
_VLMEVAL_PREPARED_DATASET_PLAIN_STATE_ADAPTER = "plain_json_v1"
_VLMEVAL_PREPARED_DATASET_MVBENCH_STATE_ADAPTER = "vlmeval_mvbench_v1"
_VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES = frozenset(
    {"dataset_name", "img_root", "skip_noimg", "meta_only", "data_path"}
)
_VLMEVAL_PREPARED_DATASET_VIDEO_STATE_ATTRIBUTES = frozenset(
    {
        "dataset_name",
        "frame_root",
        "frame_tmpl",
        "frame_tmpl_fps",
        "data_root",
        "data_file",
        "videos",
        "pack",
        "nframe",
        "fps",
        "total_pixels",
    }
)
_VLMEVAL_PREPARED_DATASET_STATE_ATTRIBUTES_BY_CLASS: dict[str, frozenset[str]] = {
    "vlmeval.dataset.image_mcq.ImageMCQDataset": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.cv_bench.CVBench": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.image_vqa.CountBenchQA": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.image_vqa.ImageVQADataset": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.image_vqa.OCRBench_v2": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.image_vqa.LogicVista": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.image_mcq.MMMUProDataset": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.blink_spatial.BlinkSpatial": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.blink_depth.BlinkDepth": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.refcoco.RefCOCODataset": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES
    | frozenset({"model_family"}),
    "vlmeval.dataset.image_yorn.ImageYORNDataset": _VLMEVAL_PREPARED_DATASET_IMAGE_STATE_ATTRIBUTES,
    "vlmeval.dataset.videomme.VideoMME": _VLMEVAL_PREPARED_DATASET_VIDEO_STATE_ATTRIBUTES | frozenset({"use_subtitle"}),
    "vlmeval.dataset.mvbench.MVBench": _VLMEVAL_PREPARED_DATASET_VIDEO_STATE_ATTRIBUTES
    | frozenset({"type_data_list", "frame_fps"}),
}
_VLMEVAL_TRUSTED_PREPARED_CACHE_AUTHS: dict[str, dict[str, object]] = {}


@dataclass(frozen=True)
class _ImmutableMediaBytes:
    """One immutable media payload read once for both identity capture and decoding."""

    payload: bytes = field(repr=False)
    decoder_key: str


_PHYSICAL_AI_AV_STUB = '''\
class PhysicalAIAVDatasetInterface:
    """Placeholder that fails only when the AV-special dataset is actually used."""

    def __init__(self, *args, **kwargs):
        raise ModuleNotFoundError(
            "No module named 'physical_ai_av'. This optional dependency is required only for "
            "AVSpecialOODReasoningBench; remove that benchmark or install physical_ai_av."
        )
'''


def _ensure_importable_optional_stub(module_name: str, source: str) -> None:
    """Make an optional-dependency stub importable without mutating process environment."""
    stub_root = Path(
        os.environ.get(
            "TOKENIZER_VLMEVAL_OPTIONAL_STUB_ROOT",
            str(Path(tempfile.gettempdir()) / "tokenizer_vlmeval_optional_stubs"),
        )
    ).expanduser()
    try:
        stub_root.mkdir(parents=True, exist_ok=True)
        stub_path = stub_root / f"{module_name}.py"
        if not stub_path.exists() or stub_path.read_text(encoding="utf-8") != source:
            stub_path.write_text(source, encoding="utf-8")
    except OSError:
        logging.exception("Failed to write VLMEval optional dependency stub for %s.", module_name)
        return

    stub_root_str = str(stub_root)
    if stub_root_str not in sys.path:
        sys.path.insert(0, stub_root_str)


def _install_vlmeval_optional_dependency_stubs() -> None:
    """Install placeholders for fork-only optional deps imported eagerly by VLMEvalKit."""
    if "physical_ai_av" in sys.modules or importlib.util.find_spec("physical_ai_av") is not None:
        return

    _ensure_importable_optional_stub("physical_ai_av", _PHYSICAL_AI_AV_STUB)

    physical_ai_av = ModuleType("physical_ai_av")

    class PhysicalAIAVDatasetInterface:
        """Placeholder that fails only when the AV-special dataset is actually used."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ModuleNotFoundError(
                "No module named 'physical_ai_av'. This optional dependency is required only for "
                "AVSpecialOODReasoningBench; remove that benchmark or install physical_ai_av."
            )

    physical_ai_av.PhysicalAIAVDatasetInterface = PhysicalAIAVDatasetInterface  # type: ignore[attr-defined]
    sys.modules["physical_ai_av"] = physical_ai_av


def _safe_vlmeval_toliststr(value: object) -> list[str]:
    """Match VLMEval ``toliststr`` semantics without executing source strings."""
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        return _parse_flat_vlmeval_literal_list(value)
    elif isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        raise NotImplementedError(f"VLMEval toliststr does not support {type(value)!r}.")
    if len(values) > 256:
        raise ValueError(f"VLMEval list-like source field contains too many values: {len(values)}.")
    string_values = [str(item) for item in values]
    if any(len(item) > 64 * 1024 * 1024 for item in string_values):
        raise ValueError("VLMEval list-like source field contains an oversized value.")
    return string_values


def _parse_flat_vlmeval_literal_list(value: str) -> list[str]:
    """Parse a flat Python list of scalar literals without constructing a whole-input AST."""
    if len(value) > 512 * 1024 * 1024:
        raise ValueError("VLMEval list-like source field is too large to parse safely.")
    values: list[str] = []
    aggregate_size = 0
    opened = False
    closed = False
    expect_value = False
    pending_sign = ""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(value).readline)
        for token_info in tokens:
            token_type = token_info.type
            token_text = token_info.string
            if token_type in {tokenize.ENCODING, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER}:
                continue
            if not opened:
                if token_type != tokenize.OP or token_text != "[":
                    raise ValueError("VLMEval list-like source field did not start with a list.")
                opened = True
                expect_value = True
                continue
            if closed:
                raise ValueError("VLMEval list-like source field has trailing tokens.")
            if expect_value:
                if token_type == tokenize.OP and token_text == "]":
                    closed = True
                    continue
                if token_type == tokenize.OP and token_text in {"+", "-"} and not pending_sign:
                    pending_sign = token_text
                    continue
                valid_name = token_type == tokenize.NAME and token_text in {"True", "False", "None"}
                if token_type not in {tokenize.STRING, tokenize.NUMBER} and not valid_name:
                    raise ValueError("VLMEval list-like source field contains a non-scalar expression.")
                if pending_sign and token_type != tokenize.NUMBER:
                    raise ValueError("VLMEval list-like source field contains an invalid signed value.")
                literal_text = f"{pending_sign}{token_text}"
                pending_sign = ""
                if len(literal_text) > 64 * 1024 * 1024:
                    raise ValueError("VLMEval list-like source field contains an oversized value.")
                try:
                    parsed_value = ast.literal_eval(literal_text)
                except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError) as exc:
                    raise ValueError("VLMEval list-like source field contains an invalid scalar literal.") from exc
                string_value = str(parsed_value)
                aggregate_size += len(string_value)
                if aggregate_size > 256 * 1024 * 1024:
                    raise ValueError("VLMEval list-like source field has oversized aggregate values.")
                values.append(string_value)
                if len(values) > 256:
                    raise ValueError(f"VLMEval list-like source field contains too many values: {len(values)}.")
                expect_value = False
                continue
            if token_type == tokenize.OP and token_text == ",":
                expect_value = True
            elif token_type == tokenize.OP and token_text == "]":
                closed = True
            else:
                raise ValueError("VLMEval list-like source field has an invalid separator.")
    except (tokenize.TokenError, IndentationError) as exc:
        raise ValueError("VLMEval list-like source field is not a valid flat literal list.") from exc
    if not opened or not closed or pending_sign:
        raise ValueError("VLMEval list-like source field is incomplete.")
    return values


def _safe_vlmeval_istype(value: object, expected_type: type) -> bool:
    """Match VLMEval ``istype`` semantics using literal parsing instead of native eval."""
    if isinstance(value, expected_type):
        return True
    if not isinstance(value, str) or len(value) > 1_048_576:
        return False
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return False
    return isinstance(parsed, expected_type)


def _install_vlmeval_safe_literal_parsers() -> None:
    """Replace loaded VLMEval aliases that otherwise call native eval on shared source rows."""
    for module_name, module in tuple(sys.modules.items()):
        if module is None or not (
            module_name == "vlmeval.smp"
            or module_name.startswith("vlmeval.smp.")
            or module_name == "vlmeval.dataset"
            or module_name.startswith("vlmeval.dataset.")
        ):
            continue
        if hasattr(module, "toliststr"):
            setattr(module, "toliststr", _safe_vlmeval_toliststr)
        if hasattr(module, "istype"):
            setattr(module, "istype", _safe_vlmeval_istype)


def _sanitize_metric_part(value: object) -> str:
    """Return a W&B-safe metric path component."""
    sanitized = re.sub(r"[^0-9A-Za-z_.@+-]+", "_", str(value).strip())
    return sanitized.strip("_") or "unknown"


def _candidate_vlmevalkit_paths(vlmevalkit_path: str | None) -> list[Path]:
    """Return explicit and environment-provided VLMEvalKit import roots."""
    candidates: list[Path] = []
    if vlmevalkit_path:
        candidates.append(Path(vlmevalkit_path).expanduser())

    for env_key in ("TOKENIZER_VLMEVALKIT_PATH", "VLMEVALKIT_PATH"):
        env_value = os.environ.get(env_key)
        if env_value:
            candidates.append(Path(env_value).expanduser())

    expanded_candidates: list[Path] = []
    for candidate in candidates:
        expanded_candidates.append(candidate)
        expanded_candidates.append(candidate / "submodules" / "vlmevalkit")
    return expanded_candidates


def _candidate_vlmeval_metric_roots(
    vlmeval_metric_root: str | None,
    vlmevalkit_path: str | None,
) -> list[Path]:
    """Return candidate internal vlmeval-metric repository roots."""
    candidates: list[Path] = []
    if vlmeval_metric_root:
        candidates.append(Path(vlmeval_metric_root).expanduser())

    env_root = os.environ.get("VLMEVAL_METRIC_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())

    for candidate in _candidate_vlmevalkit_paths(vlmevalkit_path):
        if candidate.name == "vlmevalkit" and candidate.parent.name == "submodules":
            candidates.append(candidate.parent.parent)
        candidates.append(candidate)
    return candidates


def add_vlmevalkit_path(vlmevalkit_path: str | None = None) -> Path | None:
    """Add a local VLMEvalKit checkout to ``sys.path`` when one is configured."""
    for candidate in _candidate_vlmevalkit_paths(vlmevalkit_path):
        if not (candidate / "vlmeval").is_dir():
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
        return candidate
    return None


def add_vlmeval_metric_path(
    vlmeval_metric_root: str | None = None,
    vlmevalkit_path: str | None = None,
) -> Path | None:
    """Add the internal vlmeval-metric root to ``sys.path`` when configured."""
    for candidate in _candidate_vlmeval_metric_roots(vlmeval_metric_root, vlmevalkit_path):
        if not (candidate / "vlmeval_metric").is_dir():
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
        return candidate
    return None


def _import_vlmeval_infer_data_job(vlmevalkit_path: str | None = None) -> Any:
    """Import VLMEvalKit's inference entry point, using path overrides only as a fallback."""
    _install_vlmeval_optional_dependency_stubs()
    try:
        from vlmeval.inference import infer_data_job

        return infer_data_job
    except ModuleNotFoundError as import_error:
        if not _is_missing_vlmeval_module(import_error):
            raise
        path_added = add_vlmevalkit_path(vlmevalkit_path)
        try:
            from vlmeval.inference import infer_data_job

            return infer_data_job
        except ModuleNotFoundError as fallback_error:
            if not _is_missing_vlmeval_module(fallback_error):
                raise
            cause = fallback_error if path_added is not None else import_error
            raise ModuleNotFoundError(
                "VLMEvalKit is not importable. Prefer installing the vlmeval-metric environment so "
                "`import vlmeval` works on every cluster. For local development only, set "
                "TOKENIZER_VLMEVALKIT_PATH or VLMEVALKIT_PATH to a VLMEvalKit checkout."
            ) from cause


def _import_vlmeval_video_infer_data_job(vlmevalkit_path: str | None = None) -> Any:
    """Import VLMEvalKit's video inference entry point, using path overrides only as a fallback."""
    _install_vlmeval_optional_dependency_stubs()
    try:
        from vlmeval.inference_video import infer_data_job_video

        return infer_data_job_video
    except ModuleNotFoundError as import_error:
        if not _is_missing_vlmeval_module(import_error):
            raise
        path_added = add_vlmevalkit_path(vlmevalkit_path)
        try:
            from vlmeval.inference_video import infer_data_job_video

            return infer_data_job_video
        except ModuleNotFoundError as fallback_error:
            if not _is_missing_vlmeval_module(fallback_error):
                raise
            cause = fallback_error if path_added is not None else import_error
            raise ModuleNotFoundError(
                "VLMEvalKit video inference is not importable. Prefer installing the vlmeval-metric environment so "
                "`import vlmeval` works on every cluster. For local development only, set "
                "TOKENIZER_VLMEVALKIT_PATH or VLMEVALKIT_PATH to a VLMEvalKit checkout."
            ) from cause


def _is_missing_vlmeval_module(exc: ModuleNotFoundError) -> bool:
    """Return whether ``exc`` indicates the VLMEvalKit package itself is missing."""
    missing_name = getattr(exc, "name", None)
    if missing_name is None:
        return True
    return str(missing_name) == "vlmeval" or str(missing_name).startswith("vlmeval.")


def _torch_distributed_is_initialized() -> bool:
    """Return whether torch distributed is active for this process."""
    return bool(torch.distributed.is_available() and torch.distributed.is_initialized())


def _resolve_vlmeval_rank_world() -> tuple[int, int]:
    """Return the distributed rank/world size VLMEvalKit should use for sharding."""
    if _torch_distributed_is_initialized():
        return int(torch.distributed.get_rank()), max(1, int(torch.distributed.get_world_size()))
    return 0, 1


@contextmanager
def _vlmeval_distributed_env(rank: int, world_size: int) -> Any:
    """Expose the current training rank/world size to VLMEvalKit's sharding helper."""
    env_keys = ("RANK", "WORLD_SIZE")
    original_values = {env_key: os.environ.get(env_key) for env_key in env_keys}
    os.environ["RANK"] = str(max(0, int(rank)))
    os.environ["WORLD_SIZE"] = str(max(1, int(world_size)))
    try:
        yield
    finally:
        for env_key, original_value in original_values.items():
            if original_value is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = original_value


def _get_vlmeval_object_sync_group(world_size: int) -> Any | None:
    """Return a long-timeout Gloo group for CPU-side VLMEval status synchronization."""
    global _VLMEVAL_OBJECT_SYNC_GROUP, _VLMEVAL_OBJECT_SYNC_GROUP_WORLD_SIZE

    if world_size <= 1 or not _torch_distributed_is_initialized():
        return None

    if _VLMEVAL_OBJECT_SYNC_GROUP is not None and _VLMEVAL_OBJECT_SYNC_GROUP_WORLD_SIZE == world_size:
        return _VLMEVAL_OBJECT_SYNC_GROUP

    is_gloo_available = getattr(torch.distributed, "is_gloo_available", None)
    if callable(is_gloo_available) and not bool(is_gloo_available()):
        logging.warning("Gloo is unavailable; VLMEval online object sync will use the default process group.")
        return None

    _VLMEVAL_OBJECT_SYNC_GROUP = torch.distributed.new_group(
        backend="gloo",
        timeout=_VLMEVAL_OBJECT_SYNC_TIMEOUT,
    )
    _VLMEVAL_OBJECT_SYNC_GROUP_WORLD_SIZE = world_size
    return _VLMEVAL_OBJECT_SYNC_GROUP


def broadcast_vlmeval_object_list(payload: list[object], *, src: int = 0) -> None:
    """Broadcast VLMEval online callback payloads on the CPU object-sync group."""
    if not _torch_distributed_is_initialized():
        return

    _, world_size = _resolve_vlmeval_rank_world()
    sync_group = _get_vlmeval_object_sync_group(world_size)
    torch.distributed.broadcast_object_list(payload, src=src, group=sync_group)


def _create_vlmeval_invocation_id(*, iteration: int, rank: int) -> str:
    """Return one fresh rank-coordinated identity for an online evaluation attempt."""
    local_seed = f"{int(iteration)}:{rank}:{os.getpid()}:{time.time_ns()}:".encode() + os.urandom(16)
    payload: list[object] = [hashlib.sha256(local_seed).hexdigest()[:16]]
    broadcast_vlmeval_object_list(payload, src=0)
    invocation_id = payload[0]
    if not isinstance(invocation_id, str) or re.fullmatch(r"[0-9a-f]{16}", invocation_id) is None:
        raise RuntimeError(f"Rank 0 returned an invalid VLMEval invocation identity: {invocation_id!r}.")
    return invocation_id


def _gather_vlmeval_rank_payloads(payload: dict[str, object], *, world_size: int) -> list[dict[str, object]]:
    """Gather small per-rank status payloads before any rank branches around scoring."""
    local_payload = dict(payload)
    if world_size <= 1 or not _torch_distributed_is_initialized():
        return [local_payload]

    gathered_payloads: list[object] = [None for _ in range(world_size)]
    sync_group = _get_vlmeval_object_sync_group(world_size)
    torch.distributed.all_gather_object(gathered_payloads, local_payload, group=sync_group)
    normalized_payloads: list[dict[str, object]] = []
    for rank_payload in gathered_payloads:
        if isinstance(rank_payload, dict):
            normalized_payloads.append(dict(rank_payload))
        else:
            normalized_payloads.append({"ok": False, "error": f"Invalid rank payload: {rank_payload!r}"})
    return normalized_payloads


def _rank_payloads_have_failure(payloads: list[dict[str, object]]) -> bool:
    """Return whether any gathered rank payload reported failure."""
    return any(not bool(payload.get("ok", False)) for payload in payloads)


def _rank_payload_failure_summary(payloads: list[dict[str, object]]) -> str:
    """Return a compact rank failure summary for logs."""
    failures: list[str] = []
    for payload in payloads:
        if bool(payload.get("ok", False)):
            continue
        rank = payload.get("rank", "?")
        phase = payload.get("phase", "?")
        error = payload.get("error", "unknown error")
        failures.append(f"rank={rank} phase={phase}: {error}")
    return "; ".join(failures)


def _rank_payload_numeric_values(payloads: list[dict[str, object]], key: str) -> list[float]:
    """Return numeric values for one gathered rank payload key."""
    values: list[float] = []
    for payload in payloads:
        value = payload.get(key)
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            values.append(float(value))
    return values


def _rank_payload_numeric_max(payloads: list[dict[str, object]], key: str) -> float:
    """Return the maximum gathered rank payload value for one key."""
    values = _rank_payload_numeric_values(payloads, key)
    return max(values) if values else 0.0


def _rank_payload_numeric_mean(payloads: list[dict[str, object]], key: str) -> float:
    """Return the mean gathered rank payload value for one key."""
    values = _rank_payload_numeric_values(payloads, key)
    return float(sum(values) / len(values)) if values else 0.0


def _rank_payload_positive_count(payloads: list[dict[str, object]], key: str) -> int:
    """Return how many ranks reported a positive numeric payload value."""
    return sum(1 for value in _rank_payload_numeric_values(payloads, key) if value > 0)


def _resolve_network(model: Any) -> Any:
    """Return the tokenizer network object from a trainer model wrapper or a bare network."""
    return getattr(model, "network", model)


def _resolve_text_decoder(network: Any) -> Any:
    """Return the network text decoder used for VQA generation."""
    text_decoder = getattr(network, "text_decoder_wrapper", None) or getattr(network, "text_decoder", None)
    if text_decoder is None:
        raise AttributeError("UniAE VLMEval adapter requires network.text_decoder_wrapper or network.text_decoder.")
    if not hasattr(text_decoder, "generate_answer"):
        raise AttributeError("UniAE VLMEval adapter requires text_decoder.generate_answer(...).")
    return text_decoder


def _resolve_device_dtype(network: Any) -> tuple[torch.device, torch.dtype]:
    """Infer the model device and feature dtype from network parameters."""
    if isinstance(network, torch.nn.Module):
        for parameter in network.parameters():
            dtype = parameter.dtype if parameter.dtype.is_floating_point else torch.float32
            return parameter.device, dtype
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return device, dtype


def _strip_cosmos_reason2_think(answer: str) -> str:
    """Mirror CosmosReason2 answer parsing by dropping one leading thinking block."""
    answer = _strip_terminal_special_tokens(answer)
    match = re.search(r"^\s*<think>[\s\S]*?</think>\s*([\s\S]*?)$", answer, re.DOTALL)
    if match is None:
        return answer
    return _strip_terminal_special_tokens(match.group(1))


def _strip_terminal_special_tokens(answer: str) -> str:
    """Drop terminal chat/EOS tokens that are visible when preserving think tags."""
    text = answer.strip()
    while True:
        stripped_text = text
        for token in VLMEVAL_ONLINE_TERMINAL_SPECIAL_TOKENS:
            if stripped_text.endswith(token):
                stripped_text = stripped_text[: -len(token)].strip()
                break
        if stripped_text == text:
            return text
        text = stripped_text


def postprocess_vlmeval_answer(answer: object, postprocess: str | None) -> str:
    """Apply the configured VLMEval answer postprocessor."""
    answer_text = str(answer)
    if postprocess is None:
        return answer_text

    normalized = str(postprocess).strip().lower()
    if normalized in {"", "none", "raw", "identity"}:
        return answer_text
    if normalized in {"cosmos_reason2", "cosmosreason2"}:
        return _strip_cosmos_reason2_think(answer_text)
    raise ValueError(f"Unsupported VLMEval answer postprocess mode: {postprocess!r}.")


def _list_contains_any(needles: tuple[str, ...], haystack: str | None) -> bool:
    """Return whether any dataset-name fragment appears in a VLMEval dataset name."""
    haystack_text = "" if haystack is None else str(haystack)
    return any(needle in haystack_text for needle in needles)


def _vlmeval_dataset_type(dataset: str | None) -> str:
    """Return VLMEvalKit's dataset type string when the package is importable."""
    if dataset is None:
        return ""
    grad_enabled = torch.is_grad_enabled()
    try:
        _install_vlmeval_optional_dependency_stubs()
        try:
            from vlmeval.dataset import DATASET_TYPE
        except ImportError:
            return ""
        return str(DATASET_TYPE(dataset))
    finally:
        torch.set_grad_enabled(grad_enabled)


def _vlmeval_dataset_modality(dataset: str | None) -> str:
    """Return VLMEvalKit's dataset modality string when the package is importable."""
    if dataset is None:
        return ""
    grad_enabled = torch.is_grad_enabled()
    try:
        _install_vlmeval_optional_dependency_stubs()
        try:
            from vlmeval.dataset import DATASET_MODALITY
        except ImportError:
            return ""
        return str(DATASET_MODALITY(dataset))
    finally:
        torch.set_grad_enabled(grad_enabled)


def _is_vlmeval_video_dataset(dataset: Any) -> bool:
    """Return whether a built VLMEvalKit dataset is video-modal."""
    modality = getattr(dataset, "MODALITY", "")
    return str(modality).upper() == "VIDEO"


def _is_missing_value(value: object) -> bool:
    """Return whether a row field should be treated as missing."""
    if value is None:
        return True
    try:
        import pandas as pd

        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)):
            return bool(missing)
    except (TypeError, ValueError, ModuleNotFoundError):
        return False
    return False


def _line_has(line: Any, key: str) -> bool:
    """Return whether a VLMEval row has a field."""
    try:
        return key in line
    except TypeError:
        return hasattr(line, key)


def _line_get(line: Any, key: str, default: object = None) -> object:
    """Read a field from a VLMEval row."""
    if hasattr(line, "get"):
        return line.get(key, default)
    if _line_has(line, key):
        try:
            return line[key]
        except (KeyError, TypeError):
            pass
    return getattr(line, key, default)


def _contains_chinese(text: str) -> bool:
    """Return whether a prompt contains common CJK unified ideographs."""
    return any("\u4e00" <= character <= "\u9fff" for character in text)


def _build_cosmos_reason_multi_choice_prompt(line: Any, dataset: str | None = None) -> str:
    """Build the same MCQ prompt text used by the offline CosmosReason wrapper."""
    question = str(_line_get(line, "question", ""))
    hint = _line_get(line, "hint")
    if not _is_missing_value(hint):
        question = f"{hint}\n{question}"

    options = {
        candidate: _line_get(line, candidate)
        for candidate in string.ascii_uppercase
        if _line_has(line, candidate) and not _is_missing_value(_line_get(line, candidate))
    }
    for key, item in options.items():
        question += f"\n{key}. {item}"
    prompt = question

    if options:
        if _list_contains_any(("MMMU",), dataset):
            prompt += (
                "\n请直接回答选项字母。"
                if _contains_chinese(prompt)
                else "\nPlease answer directly with only the letter of the correct option and nothing else."
            )
        else:
            prompt += (
                "\n请直接回答选项字母。"
                if _contains_chinese(prompt)
                else "\nPlease answer directly with only the letter of the correct option and nothing else. "
            )
    else:
        prompt += "\n请直接回答问题。" if _contains_chinese(prompt) else "\nAnswer the question directly."

    return prompt


def _coerce_image_paths(value: object) -> list[str]:
    """Normalize VLMEvalKit dump_image outputs to image path strings."""
    if isinstance(value, (str, Path)):
        return [str(value)]
    if value is None:
        return []
    return [str(item) for item in value]


def _call_vlmeval_dump_image(dump_image: Any, line: Any, dataset: str | None) -> object:
    """Call a VLMEvalKit image dumper across fork variants with different signatures."""
    try:
        signature = inspect.signature(dump_image)
    except (TypeError, ValueError):
        return dump_image(line)

    try:
        signature.bind(line, dataset)
    except TypeError:
        return dump_image(line)
    return dump_image(line, dataset)


def _load_image_from_path(path: str | _ImmutableMediaBytes) -> torch.Tensor:  # returns [H,W,3]
    """Load an RGB image path, immutable payload, or data URI as an HWC tensor."""
    from PIL import Image

    if isinstance(path, _ImmutableMediaBytes):
        with Image.open(io.BytesIO(path.payload)) as image:
            image_array = np.asarray(image.convert("RGB")).copy()
    elif path.startswith("data:image") and "," in path:
        encoded_payload = path.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded_payload)
        with Image.open(io.BytesIO(image_bytes)) as image:
            image_array = np.asarray(image.convert("RGB")).copy()
    else:
        with Image.open(path) as image:
            image_array = np.asarray(image.convert("RGB")).copy()
    return torch.from_numpy(image_array)  # [H,W,3]


def _validate_vlmeval_dumped_image_paths(paths: list[str]) -> list[str]:
    """Fully decode dumped image paths and return the unreadable entries."""
    invalid_paths: list[str] = []
    for path in paths:
        try:
            _load_image_from_path(path)
        except (OSError, ValueError):
            invalid_paths.append(path)
    return invalid_paths


def _remove_corrupt_vlmeval_cache_image(path: str, *, image_root: Path) -> None:
    """Remove one unreadable generated image without following links outside its cache root."""
    target = Path(path).expanduser()
    if target.is_symlink():
        raise ValueError(f"Refusing to repair symlinked VLMEval image cache entry: {target}")
    resolved_root = image_root.expanduser().resolve()
    resolved_parent = target.parent.resolve()
    if not resolved_parent.is_relative_to(resolved_root):
        raise ValueError(f"Refusing to repair VLMEval image outside dataset cache root {resolved_root}: {target}")
    if not target.is_file():
        raise ValueError(f"Unreadable VLMEval image cache entry is not a regular file: {target}")
    target.unlink()


@contextmanager
def _vlmeval_image_stage_lock(image_root: Path) -> Iterator[None]:
    """Serialize cache extraction across jobs that share one VLMEval image root."""
    image_root.mkdir(parents=True, exist_ok=True)
    lock_path = image_root / ".tokenizer_online_stage.lock"
    open_flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_CLOEXEC"):
        open_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    lock_fd = os.open(lock_path, open_flags, 0o600)
    deadline = time.monotonic() + _VLMEVAL_IMAGE_STAGE_LOCK_TIMEOUT_SECONDS
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for VLMEval image staging lock: {lock_path}") from None
                time.sleep(0.2)
        yield
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _stage_vlmeval_image_media(dataset: Any, data: Any) -> tuple[int, int]:
    """Materialize and fully validate selected images on rank 0 before sharded inference."""
    if _is_vlmeval_video_dataset(dataset):
        return 0, 0
    dump_image = getattr(dataset, "dump_image", None)
    image_root_value = getattr(dataset, "img_root", None)
    if not callable(dump_image) or not isinstance(image_root_value, (str, Path)):
        return 0, 0

    image_root = Path(image_root_value)
    staged_rows = 0
    repaired_files = 0
    with _vlmeval_image_stage_lock(image_root):
        for position in range(_data_length(data)):
            line = _get_data_row(data, position)
            target_paths = _coerce_image_paths(_call_vlmeval_dump_image(dump_image, line, dataset.dataset_name))
            if not target_paths:
                raise ValueError(
                    f"VLMEval dataset {dataset.dataset_name!r} returned no images while staging row {position}."
                )
            invalid_paths = _validate_vlmeval_dumped_image_paths(target_paths)
            if invalid_paths:
                unique_invalid_paths = list(dict.fromkeys(invalid_paths))
                for invalid_path in unique_invalid_paths:
                    _remove_corrupt_vlmeval_cache_image(invalid_path, image_root=image_root)
                repaired_files += len(unique_invalid_paths)
                target_paths = _coerce_image_paths(_call_vlmeval_dump_image(dump_image, line, dataset.dataset_name))
                remaining_invalid_paths = _validate_vlmeval_dumped_image_paths(target_paths)
                if remaining_invalid_paths:
                    raise ValueError(
                        f"VLMEval dataset {dataset.dataset_name!r} produced unreadable images after repair for "
                        f"row {position}: {remaining_invalid_paths}"
                    )
            staged_rows += 1
    return staged_rows, repaired_files


def _call_vlmeval_save_video_frames(save_video_frames: Any, video: str) -> object:
    """Call a VLMEvalKit video-frame dumper across supported signatures."""
    try:
        signature = inspect.signature(save_video_frames)
    except (TypeError, ValueError):
        return save_video_frames(video)

    try:
        signature.bind(video, False)
    except TypeError:
        return save_video_frames(video)
    return save_video_frames(video, False)


def _coerce_vlmeval_frame_paths(value: object) -> list[str]:
    """Normalize VLMEvalKit frame-dumper outputs to image path strings."""
    frame_paths = value[0] if isinstance(value, tuple) and value else value
    return _coerce_image_paths(frame_paths)


def _resolve_videomme_source_path(dataset: Any, line: Any, video: str) -> tuple[Path, Path]:
    """Resolve one Video-MME MP4 while rejecting paths outside its snapshot root."""
    data_root_value = getattr(dataset, "data_root", None)
    if not isinstance(data_root_value, (str, Path)):
        raise ValueError("Video-MME staging requires a filesystem data_root.")
    data_root = Path(data_root_value).expanduser().resolve()
    raw_video_path = _line_get(line, "video_path")
    relative_video_path = (
        Path(str(raw_video_path)) if not _is_missing_value(raw_video_path) else Path("video") / f"{video}.mp4"
    )
    source_path = relative_video_path.expanduser()
    if not source_path.is_absolute():
        source_path = data_root / source_path
    resolved_parent = source_path.parent.resolve()
    if not resolved_parent.is_relative_to(data_root):
        raise ValueError(f"Refusing to repair Video-MME source outside dataset root {data_root}: {source_path}")
    if source_path.is_symlink():
        raise ValueError(f"Refusing to repair symlinked Video-MME source: {source_path}")
    if source_path.exists() and not source_path.is_file():
        raise ValueError(f"Video-MME source is not a regular file: {source_path}")
    return source_path, data_root


def _restore_videomme_source_from_archive(source_path: Path, *, data_root: Path) -> None:
    """Atomically restore one extracted Video-MME MP4 from its pinned snapshot archive."""
    archive_matches: list[tuple[Path, str]] = []
    for archive_path in sorted(data_root.glob("video*.zip")):
        if not archive_path.is_file():
            continue
        with zipfile.ZipFile(archive_path) as archive:
            archive_matches.extend(
                (archive_path, member)
                for member in archive.namelist()
                if not member.endswith("/") and Path(member).name == source_path.name
            )
    if len(archive_matches) != 1:
        raise ValueError(
            f"Expected exactly one Video-MME archive member for {source_path.name}, found {len(archive_matches)}."
        )

    archive_path, member = archive_matches[0]
    source_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=source_path.parent,
            prefix=f".{source_path.name}.repair.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with zipfile.ZipFile(archive_path) as archive, archive.open(member) as archived_file:
                while chunk := archived_file.read(8 * 1024 * 1024):
                    temporary_file.write(chunk)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        if temporary_path.stat().st_size <= 0:
            raise ValueError(f"Video-MME archive member {member!r} is empty.")
        os.replace(temporary_path, source_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def _vlmeval_video_stage_lock(data_root: Path) -> Iterator[None]:
    """Serialize Video-MME validation and repair across jobs sharing one snapshot."""
    lock_path = data_root / ".tokenizer_online_video_stage.lock"
    open_flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_CLOEXEC"):
        open_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    lock_fd = os.open(lock_path, open_flags, 0o600)
    deadline = time.monotonic() + _VLMEVAL_VIDEO_STAGE_LOCK_TIMEOUT_SECONDS
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for VLMEval video staging lock: {lock_path}") from None
                time.sleep(0.2)
        yield
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _stage_vlmeval_video_media(dataset: Any, data: Any) -> tuple[int, int, int]:
    """Materialize selected video frames and repair corrupt Video-MME cache media on rank 0."""
    if not _is_vlmeval_video_dataset(dataset):
        return 0, 0, 0
    save_video_frames = getattr(dataset, "save_video_frames", None)
    data_root_value = getattr(dataset, "data_root", None)
    frame_root_value = getattr(dataset, "frame_root", None)
    if (
        not callable(save_video_frames)
        or not isinstance(data_root_value, (str, Path))
        or not isinstance(frame_root_value, (str, Path))
    ):
        return 0, 0, 0

    data_root = Path(data_root_value).expanduser().resolve()
    frame_root = Path(frame_root_value)
    staged_video_files = 0
    repaired_video_files = 0
    repaired_frame_files = 0
    seen_videos: set[str] = set()
    with _vlmeval_video_stage_lock(data_root):
        for position in range(_data_length(data)):
            line = _get_data_row(data, position)
            raw_video = _line_get(line, "video")
            if _is_missing_value(raw_video) or not str(raw_video):
                raise ValueError(f"VLMEval video dataset returned no video identifier while staging row {position}.")
            video = str(raw_video)
            if video in seen_videos:
                continue
            seen_videos.add(video)

            try:
                frame_result = _call_vlmeval_save_video_frames(save_video_frames, video)
            except Exception:
                if _prepared_dataset_class_identity(type(dataset)) != "vlmeval.dataset.videomme.VideoMME":
                    raise
                source_path, resolved_data_root = _resolve_videomme_source_path(dataset, line, video)
                _restore_videomme_source_from_archive(source_path, data_root=resolved_data_root)
                repaired_video_files += 1
                frame_result = _call_vlmeval_save_video_frames(save_video_frames, video)

            frame_paths = _coerce_vlmeval_frame_paths(frame_result)
            if not frame_paths:
                raise ValueError(
                    f"VLMEval dataset {dataset.dataset_name!r} returned no frames while staging video {video!r}."
                )
            if _prepared_dataset_class_identity(type(dataset)) == "vlmeval.dataset.videomme.VideoMME":
                # UniAE advertises VIDEO_LLM=True, so VideoMME's prompt passes the
                # original MP4 to the adapter and never consumes these generated
                # JPEGs. save_video_frames is still called because VideoMME uses its
                # returned indices for subtitle alignment and because a decoder
                # failure triggers the pinned-archive repair above. Fully decoding
                # every 2-fps cache JPEG here only validates bytes that cannot affect
                # the metric and can keep the GPU idle for several minutes.
                staged_video_files += 1
                continue
            invalid_frame_paths = _validate_vlmeval_dumped_image_paths(frame_paths)
            if invalid_frame_paths:
                unique_invalid_paths = list(dict.fromkeys(invalid_frame_paths))
                for invalid_path in unique_invalid_paths:
                    _remove_corrupt_vlmeval_cache_image(invalid_path, image_root=frame_root)
                repaired_frame_files += len(unique_invalid_paths)
                frame_result = _call_vlmeval_save_video_frames(save_video_frames, video)
                frame_paths = _coerce_vlmeval_frame_paths(frame_result)
                remaining_invalid_paths = _validate_vlmeval_dumped_image_paths(frame_paths)
                if remaining_invalid_paths:
                    raise ValueError(
                        f"VLMEval dataset {dataset.dataset_name!r} produced unreadable frames after repair for "
                        f"video {video!r}: {remaining_invalid_paths}"
                    )
            staged_video_files += 1
    return staged_video_files, repaired_video_files, repaired_frame_files


def _coerce_image_tensor(value: object) -> torch.Tensor:  # returns [H,W,3]
    """Convert a VLMEval image value to an RGB HWC tensor."""
    if isinstance(value, torch.Tensor):
        image = value.detach().cpu()  # [H,W,C] or [C,H,W] or [H,W]
    elif isinstance(value, np.ndarray):
        image = torch.from_numpy(np.asarray(value).copy())  # [H,W,C] or [C,H,W] or [H,W]
    elif isinstance(value, (str, _ImmutableMediaBytes)):
        image = _load_image_from_path(value)  # [H,W,3]
    elif hasattr(value, "convert"):
        image_array = np.asarray(value.convert("RGB")).copy()
        image = torch.from_numpy(image_array)  # [H,W,3]
    else:
        raise TypeError(f"Unsupported VLMEval image value type: {type(value)!r}")

    if image.ndim == 2:
        image = image.unsqueeze(-1).expand(-1, -1, 3).contiguous()  # [H,W,3]
    if image.ndim != 3:
        raise ValueError(f"VLMEval image tensor must be rank 3, got shape {tuple(image.shape)}.")
    if image.shape[0] in {1, 3, 4} and image.shape[-1] not in {1, 3, 4}:
        image = image.permute(1, 2, 0).contiguous()  # [H,W,C]
    if image.shape[-1] == 1:
        image = image.expand(-1, -1, 3).contiguous()  # [H,W,3]
    if image.shape[-1] == 4:
        image = image[..., :3].contiguous()  # [H,W,3]
    if image.shape[-1] != 3:
        raise ValueError(f"VLMEval image tensor must have 3 RGB channels, got shape {tuple(image.shape)}.")

    if image.dtype.is_floating_point:
        image = image.float()  # [H,W,3]
        if image.numel() > 0 and float(image.max()) <= 1.0:
            image = image * 255.0  # [H,W,3]
    # Preserve integer media dtypes until process_image constructs temporal
    # padding. This matches training exactly: 127.5 rounds to 127 for uint8
    # inputs and therefore normalizes to -1/255 instead of 0.
    return image.clamp(0, 255)  # [H,W,3]


def _select_video_frame_indices(
    *,
    total_frames: int,
    source_fps: float,
    fps: float | None,
    nframes: int | None,
    max_frames: int | None,
) -> list[int]:
    """Select deterministic video frame indices for tokenizer-online VLMEval."""
    if total_frames <= 0:
        raise ValueError("VLMEval video has no frames.")

    if nframes is not None and nframes > 0:
        indices = np.linspace(0, total_frames - 1, min(nframes, total_frames), dtype=np.int64).tolist()
    elif fps is not None and fps > 0 and source_fps > 0:
        required_frames = max(1, int((total_frames / source_fps) * fps))
        step_size = source_fps / fps
        indices = [min(int(frame_idx * step_size), total_frames - 1) for frame_idx in range(required_frames)]
    else:
        indices = list(range(total_frames))

    if max_frames is not None and max_frames > 0 and len(indices) > max_frames:
        sampled_positions = np.linspace(0, len(indices) - 1, max_frames, dtype=np.int64).tolist()
        indices = [indices[position] for position in sampled_positions]
    return indices or [0]


def _video_key_with_extension(media_ref: str) -> str:
    """Return a VLM decoder key with a recognized video extension."""
    lower_media_ref = media_ref.lower()
    if lower_media_ref.endswith((".mp4", ".avi", ".webm", ".mov")):
        return media_ref
    return f"{media_ref}.mp4"


def _read_video_bytes(path: str | _ImmutableMediaBytes) -> tuple[bytes, str]:
    """Read a VLMEval video source into immutable bytes plus a decoder key."""
    if isinstance(path, _ImmutableMediaBytes):
        return path.payload, path.decoder_key
    if path.startswith("data:video") and "," in path:
        encoded_payload = path.split(",", 1)[1]
        return base64.b64decode(encoded_payload), "vlmeval_online.mp4"
    return Path(path).read_bytes(), path


def _read_regular_media_payload(path: Path) -> tuple[_ImmutableMediaBytes, dict[str, object]]:
    """Read and hash one media file once so decoding consumes the attested bytes."""
    resolved_path = path.expanduser().absolute()
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    file_descriptor = os.open(resolved_path, flags)
    try:
        initial_stat = os.fstat(file_descriptor)
        if not stat.S_ISREG(initial_stat.st_mode):
            raise ValueError(f"VLMEval media is not a regular file: {resolved_path}")
        with os.fdopen(file_descriptor, "rb", closefd=False) as media_file:
            payload = media_file.read()
        final_stat = os.fstat(file_descriptor)
        # Terminal symlinks are valid dataset representations. Compare the
        # opened target with a fresh followed stat so a concurrent retarget is
        # rejected while decoding still consumes the attested immutable bytes.
        path_stat = os.stat(resolved_path, follow_symlinks=True)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(initial_stat, field) != getattr(final_stat, field) for field in stable_fields) or any(
            getattr(final_stat, field) != getattr(path_stat, field) for field in stable_fields
        ):
            raise ValueError(f"VLMEval media changed while its immutable payload was captured: {resolved_path}")
        if len(payload) != final_stat.st_size:
            raise ValueError(f"VLMEval media size changed while it was read: {resolved_path}")
        identity: dict[str, object] = {
            "representation": "regular_file_bytes",
            "content_sha256": hashlib.sha256(payload).hexdigest(),
            "num_bytes": len(payload),
        }
        return _ImmutableMediaBytes(payload=payload, decoder_key=resolved_path.name), identity
    finally:
        os.close(file_descriptor)


def _copy_in_memory_media_with_identity(
    value: torch.Tensor | np.ndarray,
) -> tuple[torch.Tensor | np.ndarray, dict[str, object]]:
    """Copy and hash one in-memory media value so later mutation cannot change decoded pixels."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous().clone()  # [*media]
        byte_tensor = tensor.view(torch.uint8)  # [*media_bytes]
        payload = byte_tensor.numpy().tobytes()
        dtype = str(tensor.dtype)
        shape = [int(size) for size in tensor.shape]
        representation = "torch_tensor_bytes"
        copied_value: torch.Tensor | np.ndarray = tensor
    else:
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError("VLMEval media identity does not support object-dtype arrays.")
        array = np.array(array, copy=True, order="C")
        payload = array.tobytes()
        dtype = array.dtype.str
        shape = [int(size) for size in array.shape]
        representation = "numpy_array_bytes"
        copied_value = array
    identity: dict[str, object] = {
        "representation": representation,
        "dtype": dtype,
        "shape": shape,
        "content_sha256": hashlib.sha256(payload).hexdigest(),
        "num_bytes": len(payload),
    }
    return copied_value, identity


def _prepare_vlmeval_media_value(
    value: object,
    *,
    media_type: str,
) -> tuple[object, dict[str, object]]:
    """Return an isolated media value plus the digest of those exact bytes/pixels."""
    if isinstance(value, _ImmutableMediaBytes):
        identity = {
            "representation": "immutable_media_bytes",
            "content_sha256": hashlib.sha256(value.payload).hexdigest(),
            "num_bytes": len(value.payload),
        }
        return value, identity
    if isinstance(value, str):
        if value.startswith("data:") and "," in value:
            encoded_payload = value.split(",", 1)[1]
            payload = base64.b64decode(encoded_payload)
            decoder_key = "vlmeval_online.mp4" if media_type == "video" else "vlmeval_online.png"
            identity = {
                "representation": "data_uri_bytes",
                "content_sha256": hashlib.sha256(payload).hexdigest(),
                "num_bytes": len(payload),
            }
            return _ImmutableMediaBytes(payload=payload, decoder_key=decoder_key), identity
        return _read_regular_media_payload(Path(value))
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return _copy_in_memory_media_with_identity(value)
    if hasattr(value, "convert"):
        rgb_array = np.asarray(value.convert("RGB")).copy()
        copied_value, identity = _copy_in_memory_media_with_identity(rgb_array)
        identity["representation"] = "pil_rgb_bytes"
        return copied_value, identity
    raise TypeError(f"VLMEval media identity does not support value type {type(value)!r}.")


def _prepare_vlmeval_prompt_media(
    media_values: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, object]]]:
    """Isolate prompt media and bind identities to the exact values passed to decoding."""
    prepared_media_values: list[dict[str, Any]] = []
    identities: list[dict[str, object]] = []
    for ordinal, media_item in enumerate(media_values):
        media_type = "video" if str(media_item.get("type", "")).lower() == "video" else "image"
        prepared_value, identity = _prepare_vlmeval_media_value(media_item.get("value"), media_type=media_type)
        prepared_media_values.append({**media_item, "value": prepared_value})
        identities.append({"ordinal": ordinal, "media_type": media_type, **identity})
    if not identities:
        raise ValueError("VLMEval generation cannot publish an empty media-content identity.")
    return prepared_media_values, identities


def _vlmeval_video_duration_seconds(value: object) -> float | None:
    """Probe source duration for row-level allocation, or request equal fallback."""
    if not isinstance(value, (str, _ImmutableMediaBytes)):
        return None
    try:
        source, _ = _read_video_bytes(value)
        metadata = probe_video(source, num_threads=1)
    except Exception:
        return None
    if metadata.num_frames <= 0 or not math.isfinite(metadata.average_fps) or metadata.average_fps <= 0.0:
        return None
    return metadata.num_frames / metadata.average_fps


def _resize_predecoded_vlmeval_video_to_token_budget(
    video: torch.Tensor,  # [T,H,W,C]
    *,
    max_video_token_length: int,
    processor_patch_size: int,
    processor_temporal_patch_size: int,
    processor_merge_size: int,
) -> torch.Tensor:  # returns [T,H',W',C]
    """Align a predecoded VLMEval video before complete-frame token capping."""
    video = normalize_predecoded_video_tensor(video, layout="thwc")  # [T,H,W,3]
    resized_height, resized_width = resolve_predecoded_video_frame_size(
        int(video.shape[1]),
        int(video.shape[2]),
        frame_count=int(video.shape[0]),
        max_video_tokens=max_video_token_length,
        min_video_tokens=16,
        patch_size=processor_patch_size,
        temporal_patch_size=processor_temporal_patch_size,
        merge_size=processor_merge_size,
    )
    return resize_predecoded_video_tensor(
        video,
        height=resized_height,
        width=resized_width,
    )  # [T,H',W',3]


def _load_video_like_s4_plain_video(
    path: str | _ImmutableMediaBytes,
    *,
    target_fps: float,
    max_video_token_length: int,
    min_fps_thres: int,
    processor_min_height_width: int,
    processor_patch_size: int,
    processor_temporal_patch_size: int,
    processor_merge_size: int,
) -> torch.Tensor:  # returns [T,H,W,3]
    """Load a video path using the same VLM-style sampler as tokenizer S4 plain-video training."""
    video, _ = _load_video_like_s4_plain_video_with_fps(
        path,
        target_fps=target_fps,
        max_video_token_length=max_video_token_length,
        min_fps_thres=min_fps_thres,
        processor_min_height_width=processor_min_height_width,
        processor_patch_size=processor_patch_size,
        processor_temporal_patch_size=processor_temporal_patch_size,
        processor_merge_size=processor_merge_size,
    )  # video: [T,H,W,3]
    return video


def _load_video_like_s4_plain_video_with_fps(
    path: str | _ImmutableMediaBytes,
    *,
    target_fps: float,
    max_video_token_length: int,
    min_fps_thres: int,
    processor_min_height_width: int,
    processor_patch_size: int,
    processor_temporal_patch_size: int,
    processor_merge_size: int,
) -> tuple[torch.Tensor, float]:  # returns video: [T,H,W,3], sampled FPS
    """Load one S4 plain video and retain the decoder's effective sampled FPS."""
    from cosmos_framework.datasets.reasoner.video_decoder_qwen import _video_decoder_qwen_func

    video_bytes, media_ref = _read_video_bytes(path)
    processor = SimpleNamespace(
        name="tokenizer_vlmeval_s4_plain_video",
        min_height_width=int(processor_min_height_width),
        patch_size=int(processor_patch_size),
        temporal_patch_size=int(processor_temporal_patch_size),
        merge_size=int(processor_merge_size),
        use_smart_resize=True,
    )
    decoded_video = _video_decoder_qwen_func(
        key=_video_key_with_extension(str(media_ref)),
        data=video_bytes,
        processor=processor,
        min_fps_thres=int(min_fps_thres),
        max_fps_thres=60,
        target_fps=float(target_fps),
        max_video_token_length=int(max_video_token_length),
        random_augmentation=False,
        frame_count_random_range=None,
    )
    if decoded_video is None:
        raise ValueError(f"VLM-style S4 video decoder could not decode {path!r}.")

    # The Qwen-style decoder contract is explicitly CTHW. Supplying that
    # provenance keeps three- and four-frame clips out of shape heuristics and
    # uses the same RGB uint8 conversion as tokenizer training.
    video = normalize_predecoded_video_tensor(decoded_video["videos"], layout="cthw")  # [T,H,W,3]
    sampled_fps = float(decoded_video["fps"])
    if not math.isfinite(sampled_fps) or sampled_fps <= 0:
        raise ValueError(f"S4 plain-video decoder returned invalid sampled FPS {sampled_fps}.")
    return video, sampled_fps


def _load_video_from_path(
    path: str | _ImmutableMediaBytes,
    *,
    fps: float | None,
    nframes: int | None,
    max_frames: int | None,
) -> torch.Tensor:  # returns [T,H,W,3]
    """Load a video path or data URI into a deterministic THWC frame tensor."""
    video, _ = _load_video_from_path_with_timestamps(
        path,
        fps=fps,
        nframes=nframes,
        max_frames=max_frames,
    )  # [T,H,W,3], [T]
    return video


def _load_video_from_path_with_timestamps(
    path: str | _ImmutableMediaBytes,
    *,
    fps: float | None,
    nframes: int | None,
    max_frames: int | None,
) -> tuple[torch.Tensor, list[float]]:  # returns video: [T,H,W,3], timestamps: [T]
    """Load selected VLMEval frames together with exact source-video timestamps."""
    source: str | bytes = path.payload if isinstance(path, _ImmutableMediaBytes) else path
    if isinstance(path, str) and path.startswith("data:video") and "," in path:
        encoded_payload = path.split(",", 1)[1]
        source = base64.b64decode(encoded_payload)

    metadata = probe_video(source, num_threads=1)
    indices = _select_video_frame_indices(
        total_frames=metadata.num_frames,
        source_fps=metadata.average_fps,
        fps=fps,
        nframes=nframes,
        max_frames=max_frames,
    )
    frames, _ = decode_frames_nhwc_uint8(source, indices, num_threads=1)  # [T,H,W,C]
    video = torch.from_numpy(np.asarray(frames).copy())  # [T,H,W,3]
    timestamps = [int(frame_index) / float(metadata.average_fps) for frame_index in indices]
    return video, timestamps


def _coerce_video_tensor(
    value: object,
    *,
    fps: float | None,
    nframes: int | None,
    max_frames: int | None,
    sampling_mode: str,
    plain_video_target_fps: float,
    plain_video_max_video_token_length: int,
    plain_video_min_fps_thres: int,
    plain_video_processor_min_height_width: int,
    plain_video_processor_patch_size: int,
    plain_video_processor_temporal_patch_size: int,
    plain_video_processor_merge_size: int,
    benchmark_sampling_contract: bool | None = None,
    return_timestamps: bool = False,
    video_layout: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, list[float]]:  # returns video: [T,H,W,3], optionally timestamps: [T]
    """Convert a VLMEval video value to an RGB THWC tensor."""
    decoded_like_s4_plain_video = False
    is_predecoded_value = isinstance(value, (torch.Tensor, np.ndarray))
    frame_timestamps: list[float] | None = None
    if benchmark_sampling_contract is None:
        has_benchmark_sampling_contract = fps is not None or nframes is not None or max_frames is not None
    else:
        has_benchmark_sampling_contract = bool(benchmark_sampling_contract)
    use_uncontracted_s4_budget = (
        sampling_mode == VLMEVAL_ONLINE_VIDEO_SAMPLING_S4_PLAIN_VIDEO and not has_benchmark_sampling_contract
    )
    if isinstance(value, (str, _ImmutableMediaBytes)):
        # Benchmark-local sampling settings define the named metric and take
        # precedence over the shared training-aligned S4 fallback.
        if use_uncontracted_s4_budget:
            video, sampled_fps = _load_video_like_s4_plain_video_with_fps(
                value,
                target_fps=plain_video_target_fps,
                max_video_token_length=plain_video_max_video_token_length,
                min_fps_thres=plain_video_min_fps_thres,
                processor_min_height_width=plain_video_processor_min_height_width,
                processor_patch_size=plain_video_processor_patch_size,
                processor_temporal_patch_size=plain_video_processor_temporal_patch_size,
                processor_merge_size=plain_video_processor_merge_size,
            )  # video: [T,H,W,3]
            frame_timestamps = [frame_index / sampled_fps for frame_index in range(int(video.shape[0]))]
            decoded_like_s4_plain_video = True
        else:
            video, frame_timestamps = _load_video_from_path_with_timestamps(
                value,
                fps=fps,
                nframes=nframes,
                max_frames=max_frames,
            )  # [T,H,W,3], [T]
    elif isinstance(value, torch.Tensor):
        video = canonicalize_predecoded_video_layout(
            value.detach().cpu(),
            layout=video_layout,
        )  # [T,H,W,3]
    elif isinstance(value, np.ndarray):
        video = canonicalize_predecoded_video_layout(
            torch.from_numpy(np.asarray(value).copy()),
            layout=video_layout,
        )  # [T,H,W,3]
    else:
        raise TypeError(f"Unsupported VLMEval video value type: {type(value)!r}")

    if video.ndim == 3:
        video = _coerce_image_tensor(video).unsqueeze(0)  # [1,H,W,3]
    if video.ndim != 4:
        raise ValueError(f"VLMEval video tensor must be rank 4, got shape {tuple(video.shape)}.")
    if video.shape[-1] == 1:
        video = video.expand(-1, -1, -1, 3).contiguous()  # [T,H,W,3]
    if video.shape[-1] == 4:
        video = video[..., :3].contiguous()  # [T,H,W,3]
    if video.shape[-1] != 3:
        raise ValueError(f"VLMEval video tensor must have 3 RGB channels, got shape {tuple(video.shape)}.")

    if frame_timestamps is None:
        effective_fps = (
            float(fps) if fps is not None and fps > 0 else 1.0 if is_predecoded_value else float(plain_video_target_fps)
        )
        if not math.isfinite(effective_fps) or effective_fps <= 0:
            raise ValueError(f"VLMEval video requires a positive finite sampled FPS, got {effective_fps}.")
        frame_timestamps = [frame_index / effective_fps for frame_index in range(int(video.shape[0]))]

    if (
        not decoded_like_s4_plain_video
        and not use_uncontracted_s4_budget
        and max_frames is not None
        and max_frames > 0
        and int(video.shape[0]) > max_frames
    ):
        frame_indices = torch.linspace(0, int(video.shape[0]) - 1, max_frames).long()  # [T']
        video = video.index_select(0, frame_indices)  # [T',H,W,3]
        frame_timestamps = [frame_timestamps[int(frame_index)] for frame_index in frame_indices.tolist()]

    if use_uncontracted_s4_budget and not decoded_like_s4_plain_video:
        video = _resize_predecoded_vlmeval_video_to_token_budget(
            video,
            max_video_token_length=plain_video_max_video_token_length,
            processor_patch_size=plain_video_processor_patch_size,
            processor_temporal_patch_size=plain_video_processor_temporal_patch_size,
            processor_merge_size=plain_video_processor_merge_size,
        )  # [T,H',W',3]

    if video.dtype.is_floating_point:
        video = video.float()  # [T,H,W,3]
        if video.numel() > 0 and float(video.max()) <= 1.0:
            video = video * 255.0  # [T,H,W,3]
    # Keep integer decoder output integral through temporal padding so the
    # checkpoint-compatible neutral value is identical to training.
    video = video.clamp(0, 255)  # [T,H,W,3]
    if len(frame_timestamps) != int(video.shape[0]):
        raise RuntimeError(
            f"VLMEval video timestamp count does not match frame count: {len(frame_timestamps)} != {video.shape[0]}."
        )
    if return_timestamps:
        return video, frame_timestamps
    return video


def _trim_video_to_temporal_patch_multiple(video: torch.Tensor, patch_time: int) -> torch.Tensor:
    """Trim long videos to a temporal length accepted by tokenizer sparse patching."""
    if patch_time <= 1:
        return video

    frame_count = int(video.shape[0])
    remainder = frame_count % int(patch_time)
    if remainder == 0 or frame_count <= int(patch_time):
        return video

    return video[: frame_count - remainder].contiguous()  # [T',H,W,3]


def _append_message_parts(
    item: Any,
    media_values: list[dict[str, Any]],
    prompt_parts: list[tuple[str, bool]],
) -> None:
    """Append ordered visual placeholders and text from a VLMEval prompt item."""
    if isinstance(item, str):
        prompt_parts.append((item, False))
        return
    if not isinstance(item, dict):
        return

    if "content" in item and "type" not in item:
        content = item["content"]
        if isinstance(content, list):
            for content_item in content:
                _append_message_parts(content_item, media_values, prompt_parts)
        else:
            _append_message_parts(content, media_values, prompt_parts)
        return

    item_type = str(item.get("type", "")).lower()
    value = item.get(
        "value",
        item.get("text", item.get("image", item.get("image_url", item.get("video")))),
    )
    if item_type in {"image", "image_url"}:
        if isinstance(value, list):
            for image_value in value:
                media_values.append({"type": "image", "value": image_value})
                prompt_parts.append((_VLMEVAL_IMAGE_PLACEHOLDER, True))
        else:
            media_values.append({"type": "image", "value": value})
            prompt_parts.append((_VLMEVAL_IMAGE_PLACEHOLDER, True))
    elif item_type == "video":
        media_item = dict(item)
        media_item["value"] = value
        media_values.append(media_item)
        prompt_parts.append((_VLMEVAL_VIDEO_PLACEHOLDER, True))
    elif item_type in {"text", "question"} or "text" in item:
        if value is None:
            return
        prompt_parts.append((str(value), False))


def _drop_generated_leading_visual_placeholders(
    prompt_parts: list[tuple[str, bool]],
    *,
    media_values: list[dict[str, Any]],
) -> list[tuple[str, bool]]:
    """Drop the generated media-first prefix when legacy prompt text supplies every placeholder."""
    nonempty_prompt_parts = [(text, is_generated) for text, is_generated in prompt_parts if text]
    media_count = len(media_values)
    if len(nonempty_prompt_parts) < media_count:
        return nonempty_prompt_parts

    generated_prefix = nonempty_prompt_parts[:media_count]
    expected_prefix = [
        (
            _VLMEVAL_VIDEO_PLACEHOLDER
            if str(media_item.get("type", "")).lower() == "video"
            else _VLMEVAL_IMAGE_PLACEHOLDER
        )
        for media_item in media_values
    ]
    if [text for text, _is_generated in generated_prefix] != expected_prefix or not all(
        is_generated for _text, is_generated in generated_prefix
    ):
        return nonempty_prompt_parts

    remaining_prompt_parts = nonempty_prompt_parts[media_count:]
    if any(is_generated for _text, is_generated in remaining_prompt_parts):
        return nonempty_prompt_parts
    placeholder_pattern = re.compile(f"{re.escape(_VLMEVAL_IMAGE_PLACEHOLDER)}|{re.escape(_VLMEVAL_VIDEO_PLACEHOLDER)}")
    authored_placeholders = [
        placeholder_match.group(0)
        for text, _is_generated in remaining_prompt_parts
        for placeholder_match in placeholder_pattern.finditer(text)
    ]
    if authored_placeholders != expected_prefix and authored_placeholders != [_VLMEVAL_IMAGE_PLACEHOLDER] * media_count:
        return nonempty_prompt_parts
    return remaining_prompt_parts


def _split_vlmeval_message(message: Any) -> tuple[list[dict[str, Any]], str]:
    """Split a VLMEval prompt while preserving visual placement in question text."""
    media_values: list[dict[str, Any]] = []
    prompt_parts: list[tuple[str, bool]] = []
    if isinstance(message, list):
        for item in message:
            _append_message_parts(item, media_values, prompt_parts)
    else:
        _append_message_parts(message, media_values, prompt_parts)
    if not media_values:
        raise ValueError("VLMEval online adapter requires at least one image or video item.")
    prompt_parts = _drop_generated_leading_visual_placeholders(
        prompt_parts,
        media_values=media_values,
    )
    question = "\n".join(text for text, _is_generated in prompt_parts).strip()
    textual_question = question.replace(_VLMEVAL_IMAGE_PLACEHOLDER, "").replace(
        _VLMEVAL_VIDEO_PLACEHOLDER,
        "",
    )
    if not textual_question.strip():
        raise ValueError("VLMEval online adapter requires a non-empty text question.")
    question = question.replace(_VLMEVAL_VIDEO_PLACEHOLDER, _VLMEVAL_IMAGE_PLACEHOLDER)
    if question.count(_VLMEVAL_IMAGE_PLACEHOLDER) != len(media_values):
        raise ValueError(
            "VLMEval prompt visual placeholders do not match ordered media payloads: "
            f"{question.count(_VLMEVAL_IMAGE_PLACEHOLDER)} != {len(media_values)}."
        )
    return media_values, question


def _normalize_video_sampling_mode(video_sampling_mode: str) -> str:
    """Return a validated tokenizer-online VLMEval video sampling mode."""
    normalized = str(video_sampling_mode).strip().lower()
    if normalized not in VLMEVAL_ONLINE_VIDEO_SAMPLING_MODES:
        raise ValueError(
            f"Unsupported VLMEval video sampling mode {video_sampling_mode!r}; "
            f"expected one of {sorted(VLMEVAL_ONLINE_VIDEO_SAMPLING_MODES)}."
        )
    return normalized


def _split_generation_result(answer_result: object) -> tuple[object, dict[str, object]]:
    """Split a text-decoder answer from optional generation metadata."""
    if isinstance(answer_result, tuple) and len(answer_result) == 2 and isinstance(answer_result[1], dict):
        return answer_result[0], dict(answer_result[1])
    return answer_result, {}


def _normalize_generation_metadata(metadata: dict[str, object], max_new_tokens: int) -> dict[str, object]:
    """Return W&B-friendly generation metadata for one VLMEval sample."""
    record: dict[str, object] = {"max_new_tokens": int(max_new_tokens)}
    generated_tokens = metadata.get("generated_tokens")
    if _is_numeric(generated_tokens):
        record["generated_tokens"] = int(generated_tokens)

    for key in ("truncated", "finished_with_eos"):
        value = metadata.get(key)
        if isinstance(value, (bool, np.bool_)):
            record[key] = bool(value)
    return record


def _summarize_generation_records(records: list[dict[str, object]]) -> dict[str, float]:
    """Summarize per-sample decoder metadata for online monitoring."""
    if not records:
        return {}

    summary: dict[str, float] = {"generation_records": float(len(records))}
    effective_max_new_tokens = [
        int(record["max_new_tokens"]) for record in records if _is_numeric(record.get("max_new_tokens"))
    ]
    if effective_max_new_tokens:
        summary["effective_max_new_tokens_min"] = float(min(effective_max_new_tokens))
        summary["effective_max_new_tokens_max"] = float(max(effective_max_new_tokens))

    generated_tokens = [
        int(record["generated_tokens"]) for record in records if _is_numeric(record.get("generated_tokens"))
    ]
    if generated_tokens:
        summary["generated_tokens_mean"] = float(sum(generated_tokens) / len(generated_tokens))
        summary["generated_tokens_max"] = float(max(generated_tokens))

    truncated_flags = [bool(record["truncated"]) for record in records if isinstance(record.get("truncated"), bool)]
    if truncated_flags:
        truncated_count = sum(1 for value in truncated_flags if value)
        summary["truncated_count"] = float(truncated_count)
        summary["truncated_rate"] = float(truncated_count / len(truncated_flags))

    eos_flags = [
        bool(record["finished_with_eos"]) for record in records if isinstance(record.get("finished_with_eos"), bool)
    ]
    if eos_flags:
        eos_count = sum(1 for value in eos_flags if value)
        summary["finished_with_eos_rate"] = float(eos_count / len(eos_flags))
    return summary


class UniAEVLMEvalAdapter:
    """Minimal VLMEvalKit model wrapper around the tokenizer UniAE network."""

    is_api = False
    VIDEO_LLM = True

    def __init__(
        self,
        model: Any,
        *,
        patch_size: tuple[int, int, int] = (1, 16, 16),
        min_resolution: tuple[int, int] = (384, 384),
        max_resolution: tuple[int, int] = (384, 384),
        min_pixels: int | None = None,
        max_pixels: int | None = 384 * 384,
        size_factor: int = 16,
        temporal_padding_to: int = 1,
        padding_type: str = "zero",
        downsample_strategy: str = "single_pass",
        max_new_tokens: int = 2048,
        do_sample: bool = False,
        temperature: float = 0.0,
        answer_postprocess: str | None = VLMEVAL_ONLINE_DEFAULT_ANSWER_POSTPROCESS,
        thinking_mode: str = VLMEVAL_ONLINE_DEFAULT_THINKING_MODE,
        system_prompt: str = "You are a helpful assistant.",
        video_max_frames: int | None = 64,
        video_max_pixels: int | None = None,
        video_sampling_mode: str = VLMEVAL_ONLINE_VIDEO_SAMPLING_FRAME_INDICES,
        plain_video_target_fps: float = 4.0,
        plain_video_max_video_token_length: int = 12_288,
        plain_video_min_fps_thres: int = 2,
        plain_video_processor_min_height_width: int = 64,
        plain_video_processor_patch_size: int = 16,
        plain_video_processor_temporal_patch_size: int = 1,
        plain_video_processor_merge_size: int = 2,
        video_framewise_image_encoding: bool = False,
        row_level_media_budget: bool = False,
        max_context_tokens: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.network = _resolve_network(model)
        self.text_decoder = _resolve_text_decoder(self.network)
        # Under training the parameters are FP32 masters, so generation has to run inside
        # the model's autocast context to compute in its configured precision.
        self._model = model
        inferred_device, inferred_dtype = _resolve_device_dtype(self.network)
        self.device = device or inferred_device
        self.dtype = dtype or inferred_dtype
        self.patch_size = tuple(int(value) for value in patch_size)
        self.min_resolution = tuple(int(value) for value in min_resolution)
        self.max_resolution = tuple(int(value) for value in max_resolution)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.size_factor = int(size_factor)
        self.temporal_padding_to = int(temporal_padding_to)
        self.padding_type = str(padding_type)
        self.downsample_strategy = str(downsample_strategy)
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.answer_postprocess = answer_postprocess
        self.thinking_mode = normalize_vqa_thinking_mode(thinking_mode)
        self.system_prompt = str(system_prompt)
        self.video_max_frames = int(video_max_frames) if video_max_frames is not None else None
        self.video_max_pixels = int(video_max_pixels) if video_max_pixels is not None else None
        self.video_sampling_mode = _normalize_video_sampling_mode(video_sampling_mode)
        self.plain_video_target_fps = float(plain_video_target_fps)
        self.plain_video_max_video_token_length = int(plain_video_max_video_token_length)
        self.plain_video_min_fps_thres = int(plain_video_min_fps_thres)
        self.plain_video_processor_min_height_width = int(plain_video_processor_min_height_width)
        self.plain_video_processor_patch_size = int(plain_video_processor_patch_size)
        self.plain_video_processor_temporal_patch_size = int(plain_video_processor_temporal_patch_size)
        self.plain_video_processor_merge_size = int(plain_video_processor_merge_size)
        self.video_framewise_image_encoding = bool(video_framewise_image_encoding)
        self.row_level_media_budget = bool(row_level_media_budget)
        self.max_context_tokens = int(max_context_tokens) if max_context_tokens is not None else None
        if self.max_context_tokens is not None and self.max_context_tokens <= 0:
            raise ValueError(f"max_context_tokens must be positive when set, got {max_context_tokens!r}.")
        self.dump_image = None
        self.kwargs: dict[str, Any] = {}
        self.generation_records: list[dict[str, object]] = []
        self.media_content_records: list[list[dict[str, object]]] = []
        self.video_default_kwargs: dict[str, Any] = {}
        self.spatial_pool_size = int(getattr(self.text_decoder, "spatial_pool_size", 1) or 1)

    def set_dump_image(self, dump_image: Any) -> None:
        """Store VLMEvalKit's image dumper callback for API compatibility."""
        self.dump_image = dump_image

    def reset_generation_records(self) -> None:
        """Clear per-sample decoder metadata before one benchmark run."""
        self.generation_records.clear()
        self.media_content_records.clear()

    def set_max_new_tokens(self, max_new_tokens: int) -> None:
        """Update the benchmark-local generation length cap."""
        self.max_new_tokens = max(1, int(max_new_tokens))

    def set_generation_config(self, *, max_new_tokens: int, do_sample: bool, temperature: float) -> None:
        """Update benchmark-local generation settings."""
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.kwargs = {}

    def set_video_default_kwargs(self, video_default_kwargs: Mapping[str, Any] | None = None) -> None:
        """Update benchmark-local defaults for VLMEval video prompt items."""
        self.video_default_kwargs = dict(video_default_kwargs or {})

    def _pop_prompt_generation_config(self) -> tuple[int, bool, float]:
        """Return and clear generation overrides set by ``build_prompt``."""
        prompt_kwargs = dict(self.kwargs)
        self.kwargs = {}
        max_new_tokens = prompt_kwargs.get("max_new_tokens", self.max_new_tokens)
        do_sample = prompt_kwargs.get("do_sample", self.do_sample)
        temperature = prompt_kwargs.get("temperature", self.temperature)
        return max(1, int(max_new_tokens)), bool(do_sample), float(temperature)

    def use_custom_prompt(self, dataset: str | None = None) -> bool:
        """Return whether to mirror the offline CosmosReason custom prompt for this dataset."""
        if dataset is None:
            return False
        if _vlmeval_dataset_modality(dataset).upper() == "VIDEO":
            return False
        if _list_contains_any(COSMOS_REASON_CUSTOM_PROMPT_DATASETS, dataset):
            return True

        dataset_type = _vlmeval_dataset_type(dataset)
        if dataset_type == "MCQ" or dataset_type.startswith("MCQ"):
            return False
        if _list_contains_any(COSMOS_REASON_DATASET_PROMPT_DATASETS, dataset):
            return False
        if _list_contains_any(COSMOS_REASON_RAW_MATH_PROMPT_DATASETS, dataset):
            return False
        if _list_contains_any(COSMOS_REASON_RAW_OPEN_PROMPT_DATASETS, dataset):
            return False
        return True

    def build_prompt(self, line: Any, dataset: str | None = None) -> list[dict[str, str]]:
        """Build the image-first prompt used by the offline CosmosReason wrapper."""
        if not self.use_custom_prompt(dataset):
            raise ValueError(f"Tokenizer VLMEval custom prompt is disabled for dataset {dataset!r}.")
        if self.dump_image is None:
            raise ValueError("Tokenizer VLMEval custom prompt requires VLMEvalKit dataset.dump_image.")

        target_paths = _coerce_image_paths(_call_vlmeval_dump_image(self.dump_image, line, dataset))
        if not target_paths:
            raise ValueError(f"VLMEval dataset {dataset!r} did not return any dumped image paths.")

        self.kwargs = {"do_sample": False, "max_new_tokens": 128, "top_p": None, "num_beams": 1}
        dataset_type = _vlmeval_dataset_type(dataset)
        question = str(_line_get(line, "question", ""))
        if dataset_type == "Y/N":
            if _list_contains_any(("MME",), dataset):
                prompt = question + " Answer the question using a single word or phrase."
            elif _list_contains_any(("HallusionBench", "AMBER"), dataset):
                prompt = question + " Please answer yes or no."
            else:
                prompt = question
        elif dataset_type == "MCQ" or dataset_type.startswith("MCQ"):
            prompt = _build_cosmos_reason_multi_choice_prompt(line, dataset)
        elif dataset_type == "VQA":
            if _list_contains_any(("MathVista",), dataset):
                prompt = (
                    question
                    + " Answer the question with a step-by-step process if the problem is complex, otherwise answer "
                    + 'directly. Finally give the final answer with "The answer is ..."'
                )
            elif _list_contains_any(("LLaVABench", "WildVision"), dataset):
                prompt = question + "\nAnswer this question in detail."
            elif _list_contains_any(COSMOS_REASON_SINGLE_WORD_VQA_DATASETS, dataset):
                prompt = question + "\nAnswer the question using a single word or phrase."
            elif _list_contains_any(COSMOS_REASON_RAW_VQA_DATASETS, dataset):
                prompt = question
            else:
                prompt = question + "\nAnswer the question using a single word or phrase."
        else:
            prompt = question

        message = [dict(type="image", value=target_path) for target_path in target_paths]
        message.append(dict(type="text", value=prompt))
        return message

    def _effective_video_max_frames(self, media_item: dict[str, Any]) -> int | None:
        """Return the bounded frame cap for one VLMEval video item."""
        item_max_frames = media_item.get("max_frames")
        item_max_frames = int(item_max_frames) if item_max_frames is not None else None
        if self.video_max_frames is None:
            return item_max_frames
        if item_max_frames is None:
            return self.video_max_frames
        return min(self.video_max_frames, item_max_frames)

    def _effective_video_max_pixels(self, video: torch.Tensor, media_item: dict[str, Any]) -> int | None:
        """Return the per-frame max-pixels budget for one decoded video."""
        max_pixels = self.video_max_pixels if self.video_max_pixels is not None else self.max_pixels
        total_pixels = media_item.get("total_pixels")
        if total_pixels is None:
            return max_pixels
        per_frame_pixels = max(1, int(total_pixels) // max(1, int(video.shape[0])))
        if max_pixels is None:
            return per_frame_pixels
        return min(max_pixels, per_frame_pixels)

    @contextmanager
    def _framewise_encoder_window(self) -> Iterator[None]:
        """Disable temporal attention between every VQA visual position.

        In frame-wise S4 VQA, both standalone images and sampled video frames
        are independent image-encoder segments. Temporal reasoning happens in
        the language model over the ordered visual-token blocks.
        """
        if not self.video_framewise_image_encoding:
            yield
            return
        if not hasattr(self.network, "num_sample_frames_batch_size"):
            raise AttributeError("Frame-wise VLMEval encoding requires network.num_sample_frames_batch_size.")

        original_frame_batch_size = self.network.num_sample_frames_batch_size
        self.network.num_sample_frames_batch_size = int(self.patch_size[0])
        try:
            yield
        finally:
            self.network.num_sample_frames_batch_size = original_frame_batch_size

    def _encode_media(
        self,
        media_values: list[dict[str, Any]],
    ) -> tuple[SparseTensor, list[int], list[list[int]], list[list[str]]]:
        """Convert image/video prompt values to the sparse tensor consumed by UniAE."""
        feats_by_image: list[torch.Tensor] = []
        coords_by_image: list[torch.Tensor] = []
        image_token_counts_by_visual: list[int] = []
        image_token_block_counts_by_visual: list[list[int]] = []
        image_token_block_prefixes_by_visual: list[list[str]] = []
        effective_media_values = [
            {**self.video_default_kwargs, **media_item}
            if str(media_item.get("type", "")).lower() == "video" and self.video_default_kwargs
            else media_item
            for media_item in media_values
        ]
        image_indices = [
            index
            for index, media_item in enumerate(effective_media_values)
            if str(media_item.get("type", "")).lower() != "video"
        ]
        image_budget_by_index: dict[int, int] = {}
        if image_indices and self.max_pixels is not None:
            if self.row_level_media_budget:
                image_budgets = allocate_integer_row_budget(
                    self.max_pixels,
                    len(image_indices),
                    min_per_item=self.min_pixels or 1,
                )
                if image_budgets is None:
                    raise ValueError(
                        f"Multi-image prompt with {len(image_indices)} images cannot satisfy "
                        f"min_pixels={self.min_pixels} inside the row-level max_pixels={self.max_pixels} budget."
                    )
            else:
                legacy_image_budget = self.max_pixels // len(image_indices)
                if self.min_pixels is not None and legacy_image_budget < self.min_pixels:
                    raise ValueError(
                        f"Multi-image prompt with {len(image_indices)} images cannot satisfy "
                        f"min_pixels={self.min_pixels} inside the row-level max_pixels={self.max_pixels} budget."
                    )
                image_budgets = [legacy_image_budget] * len(image_indices)
            image_budget_by_index = dict(zip(image_indices, image_budgets, strict=True))

        fallback_video_indices = [
            index
            for index, media_item in enumerate(effective_media_values)
            if (
                str(media_item.get("type", "")).lower() == "video"
                and self.video_sampling_mode == VLMEVAL_ONLINE_VIDEO_SAMPLING_S4_PLAIN_VIDEO
                and not any(media_item.get(key) is not None for key in ("fps", "nframes", "max_frames", "total_pixels"))
            )
        ]
        video_budget_by_index: dict[int, int] = {}
        if self.row_level_media_budget and len(fallback_video_indices) > 1:
            durations = [
                _vlmeval_video_duration_seconds(effective_media_values[index].get("value"))
                for index in fallback_video_indices
            ]
            duration_weights = (
                [float(duration) for duration in durations if duration is not None]
                if all(duration is not None for duration in durations)
                else None
            )
            video_budgets = allocate_integer_row_budget(
                self.plain_video_max_video_token_length,
                len(fallback_video_indices),
                weights=duration_weights,
                min_per_item=16,
            )
            if video_budgets is None:
                raise ValueError(
                    f"Multi-video prompt with {len(fallback_video_indices)} videos cannot satisfy the "
                    f"minimum token budget inside row total {self.plain_video_max_video_token_length}."
                )
            video_budget_by_index = dict(zip(fallback_video_indices, video_budgets, strict=True))

        time_offset = 0
        for media_index, media_item in enumerate(effective_media_values):
            media_type = str(media_item.get("type", "")).lower()
            video_max_pooled_tokens: int | None = None
            frame_timestamps: list[float] | None = None
            if media_type == "video":
                has_benchmark_sampling_contract = any(
                    media_item.get(key) is not None for key in ("fps", "nframes", "max_frames", "total_pixels")
                )
                plain_video_token_budget = video_budget_by_index.get(
                    media_index,
                    self.plain_video_max_video_token_length,
                )
                max_frames = self._effective_video_max_frames(media_item)
                coerced_video = _coerce_video_tensor(
                    media_item.get("value"),
                    fps=float(media_item["fps"]) if media_item.get("fps") is not None else None,
                    nframes=int(media_item["nframes"]) if media_item.get("nframes") is not None else None,
                    max_frames=max_frames,
                    sampling_mode=self.video_sampling_mode,
                    plain_video_target_fps=self.plain_video_target_fps,
                    plain_video_max_video_token_length=plain_video_token_budget,
                    plain_video_min_fps_thres=self.plain_video_min_fps_thres,
                    plain_video_processor_min_height_width=self.plain_video_processor_min_height_width,
                    plain_video_processor_patch_size=self.plain_video_processor_patch_size,
                    plain_video_processor_temporal_patch_size=self.plain_video_processor_temporal_patch_size,
                    plain_video_processor_merge_size=self.plain_video_processor_merge_size,
                    benchmark_sampling_contract=has_benchmark_sampling_contract,
                    return_timestamps=self.video_framewise_image_encoding,
                    video_layout=media_item.get(PREDECODED_VIDEO_LAYOUT_KEY),
                )
                if self.video_framewise_image_encoding:
                    if not isinstance(coerced_video, tuple):
                        raise TypeError("Frame-wise VLMEval video decoding did not return timestamps.")
                    image, frame_timestamps = coerced_video  # [T,H,W,3], [T]
                else:
                    if not isinstance(coerced_video, torch.Tensor):
                        raise TypeError("Tubelet VLMEval video decoding unexpectedly returned timestamps.")
                    image = coerced_video  # [T,H,W,3]
                media_min_pixels = self.min_pixels
                media_patch_size = self.patch_size
                if self.video_framewise_image_encoding:
                    total_pixels = media_item.get("total_pixels")
                    if total_pixels is not None:
                        pooled_patch_area = (int(self.patch_size[1]) * self.spatial_pool_size) ** 2
                        video_max_pooled_tokens = max(1, int(total_pixels) // pooled_patch_area)
                    elif self.video_sampling_mode == VLMEVAL_ONLINE_VIDEO_SAMPLING_S4_PLAIN_VIDEO:
                        video_max_pooled_tokens = plain_video_token_budget
                    if (
                        self.video_sampling_mode == VLMEVAL_ONLINE_VIDEO_SAMPLING_S4_PLAIN_VIDEO
                        and not has_benchmark_sampling_contract
                    ):
                        # The shared smart-video decoder has already jointly
                        # selected frame count and spatial size under its token
                        # cap, so preserve that exact frame grid.
                        frame_pixels = int(image.shape[1]) * int(image.shape[2])
                        media_min_pixels = frame_pixels
                        max_pixels = frame_pixels
                    else:
                        max_pixels = self._effective_video_max_pixels(image, media_item)
                    media_patch_size = (1, int(self.patch_size[1]), int(self.patch_size[2]))
                    temporal_padding_to = 1
                else:
                    image = _trim_video_to_temporal_patch_multiple(image, self.patch_size[0])  # [T',H,W,3]
                    max_pixels = self._effective_video_max_pixels(image, media_item)
                    temporal_padding_to = self.patch_size[0]
            else:
                image = _coerce_image_tensor(media_item.get("value"))  # [H,W,3]
                media_min_pixels = self.min_pixels
                max_pixels = image_budget_by_index.get(media_index, self.max_pixels)
                temporal_padding_to = self.temporal_padding_to
                media_patch_size = self.patch_size

            feats, coords = process_image(
                image=image,
                patch_size=media_patch_size,
                min_resolution=self.min_resolution,
                max_resolution=self.max_resolution,
                min_pixels=media_min_pixels,
                max_pixels=max_pixels,
                size_factor=self.size_factor,
                random_crop=False,
                random_resolution=False,
                padding_type=self.padding_type,
                temporal_padding_to=temporal_padding_to,
                no_255norm=False,
                downsample_strategy=self.downsample_strategy,
                preserve_spatial_geometry=True,
            )  # feats: [N,D], coords: [N,4]
            if media_type == "video" and self.video_framewise_image_encoding:
                if frame_timestamps is None:
                    raise RuntimeError("Frame-wise VLMEval encoding requires one timestamp per decoded frame.")
                source_frame_indices = torch.arange(
                    int(torch.unique_consecutive(coords[:, 0]).numel()),
                    dtype=torch.long,
                    device=coords.device,
                )  # [T]
                # Enforce the complete-frame token cap while features still
                # contain one slot, before the four-slot checkpoint expansion.
                if video_max_pooled_tokens is not None:
                    feats, coords, source_frame_indices = subsample_framewise_sparse_video_to_token_budget_with_indices(
                        feats,
                        coords,
                        max_pooled_tokens=video_max_pooled_tokens,
                        spatial_pool_size=self.spatial_pool_size,
                    )  # feats: [N',D], coords: [N',4], source_frame_indices: [T']
                retained_frame_timestamps = [
                    frame_timestamps[int(source_frame_index)] for source_frame_index in source_frame_indices.tolist()
                ]
                block_counts, block_prefixes = build_signemo_framewise_video_prompt_layout_from_timestamps(
                    coords,
                    spatial_pool_size=self.spatial_pool_size,
                    frame_timestamps=retained_frame_timestamps,
                )
                image_token_block_counts_by_visual.append(block_counts)
                image_token_block_prefixes_by_visual.append(block_prefixes)
                neutral_raw_value = (torch.zeros((), dtype=image.dtype) + 127.5).to(image)  # []
                neutral_padding_value = float((neutral_raw_value.float() / 127.5 - 1.0).item())
                feats = expand_frame_patch_features_for_image_encoding(
                    feats,
                    temporal_patch_size=int(self.patch_size[0]),
                    padding_type=self.padding_type,
                    neutral_padding_value=neutral_padding_value,
                )  # [N,Pt*Ph*Pw*C]
            else:
                token_count = calculate_pooled_patch_count(coords, self.spatial_pool_size)
                image_token_block_counts_by_visual.append([token_count])
                image_token_block_prefixes_by_visual.append([""])
            coords = coords.clone()  # [N,4]
            image_token_counts_by_visual.append(calculate_pooled_patch_count(coords, self.spatial_pool_size))
            coords[:, 0] += time_offset  # [N,4]
            time_offset = int(coords[:, 0].max().item()) + 1
            feats_by_image.append(feats)  # [N,D]
            coords_by_image.append(coords)  # [N,4]

        feats = torch.cat(feats_by_image, dim=0).to(device=self.device, dtype=self.dtype)  # [N,D]
        coords = torch.cat(coords_by_image, dim=0)  # [N,4]
        batch_col = torch.zeros(coords.shape[0], 1, dtype=coords.dtype, device=coords.device)  # [N,1]
        coords = torch.cat([batch_col, coords], dim=1).to(device=self.device)  # [N,5]
        return (
            SparseTensor(feats=feats, coords=coords),
            image_token_counts_by_visual,
            image_token_block_counts_by_visual,
            image_token_block_prefixes_by_visual,
        )

    def generate(self, message: Any, dataset: str | None = None) -> str:
        """VLMEvalKit entry point."""
        return self.generate_inner(message=message, dataset=dataset)

    def generate_inner(self, message: Any, dataset: str | None = None) -> str:
        """Generate a VQA answer for one VLMEvalKit prompt."""
        del dataset
        effective_max_new_tokens, effective_do_sample, effective_temperature = self._pop_prompt_generation_config()
        media_values, question = _split_vlmeval_message(message)
        prepared_media_values, media_content_identity = _prepare_vlmeval_prompt_media(media_values)
        (
            x,
            image_token_counts_by_visual,
            image_token_block_counts_by_visual,
            image_token_block_prefixes_by_visual,
        ) = self._encode_media(prepared_media_values)

        network_was_training = bool(getattr(self.network, "training", False))
        decoder_was_training = bool(getattr(self.text_decoder, "training", False))
        if hasattr(self.network, "eval"):
            self.network.eval()
        if hasattr(self.text_decoder, "eval"):
            self.text_decoder.eval()
        prompt_layout_kwargs: dict[str, object] = {}
        if any(len(block_counts) > 1 for block_counts in image_token_block_counts_by_visual) or any(
            any(bool(prefix) for prefix in block_prefixes) for block_prefixes in image_token_block_prefixes_by_visual
        ):
            prompt_layout_kwargs = {
                "image_token_block_counts_by_visual": image_token_block_counts_by_visual,
                "image_token_block_prefixes_by_visual": image_token_block_prefixes_by_visual,
            }
        visual_media_types = [
            "video" if str(media_item.get("type", "")).lower() == "video" else "image" for media_item in media_values
        ]
        prompt_layout_kwargs["visual_media_types"] = visual_media_types
        if self.max_context_tokens is not None:
            prompt_layout_kwargs["max_context_tokens"] = self.max_context_tokens
        try:
            with torch.no_grad(), model_compute_autocast(self._model), self._framewise_encoder_window():
                _, _, x_no_proj = self.network.encode(x, normalize=False, compute_image_feat=False)
                answer = self.text_decoder.generate_answer(
                    image_feats_tensor=x_no_proj.feats,
                    image_coords=x_no_proj.coords,
                    question=question,
                    max_new_tokens=effective_max_new_tokens,
                    do_sample=effective_do_sample,
                    temperature=effective_temperature,
                    image_token_counts_by_visual=image_token_counts_by_visual,
                    thinking_mode=self.thinking_mode,
                    system_prompt=self.system_prompt,
                    decode_skip_special_tokens=self.thinking_mode == VQA_THINKING_MODE_OFF,
                    return_metadata=True,
                    **prompt_layout_kwargs,
                )
        finally:
            if hasattr(self.network, "train"):
                self.network.train(network_was_training)
            if hasattr(self.text_decoder, "train"):
                self.text_decoder.train(decoder_was_training)
        answer, metadata = _split_generation_result(answer)
        self.generation_records.append(_normalize_generation_metadata(metadata, effective_max_new_tokens))
        self.media_content_records.append(media_content_identity)
        return postprocess_vlmeval_answer(answer, self.answer_postprocess)


def _to_plain_config_value(value: Any) -> Any:
    """Convert OmegaConf-style containers to plain Python values."""
    if isinstance(value, Mapping):
        return {str(key): _to_plain_config_value(nested_value) for key, nested_value in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_plain_config_value(item) for item in value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_to_plain_config_value(item) for item in value]
    return value


def _normalize_benchmark(benchmark: str | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a benchmark name or config dict to a config dict."""
    if isinstance(benchmark, str):
        return {"name": benchmark, "dataset_name": benchmark}
    if not isinstance(benchmark, Mapping):
        raise TypeError(f"VLMEval benchmark must be a string or mapping, got {type(benchmark)!r}.")
    normalized = _to_plain_config_value(benchmark)
    if "name" not in normalized:
        normalized["name"] = normalized.get("dataset_name", normalized.get("dataset", "vlmeval"))
    if "dataset_name" not in normalized:
        normalized["dataset_name"] = normalized["name"]
    return normalized


def _filter_kwargs_for_callable(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop kwargs unsupported by a callable without ``**kwargs``."""
    signature = inspect.signature(callable_obj)
    has_var_keyword = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
    )
    if has_var_keyword:
        return kwargs
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


def _callable_accepts_keyword(callable_obj: Any, keyword: str) -> bool:
    """Return whether a callable accepts a keyword directly or through ``**kwargs``."""
    signature = inspect.signature(callable_obj)
    if keyword in signature.parameters:
        return True
    return any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values())


def _data_length(data: Any) -> int:
    """Return the row count for a VLMEvalKit data table or sequence."""
    return int(len(data))


def _get_data_row(data: Any, position: int) -> Any:
    """Return a row by positional index from a VLMEvalKit data table or sequence."""
    if hasattr(data, "iloc"):
        return data.iloc[int(position)]
    return data[int(position)]


def _get_data_index(data: Any, position: int) -> object:
    """Return a stable display index for one row when the data table exposes one."""
    if hasattr(data, "index"):
        try:
            return data.index[int(position)]
        except (IndexError, KeyError, TypeError):
            return int(position)
    return int(position)


def _select_data_positions(data: Any, positions: list[int]) -> Any:
    """Return a positional subset while preserving common VLMEvalKit table types."""
    if hasattr(data, "iloc"):
        return data.iloc[positions].copy()
    if isinstance(data, tuple):
        return tuple(data[position] for position in positions)
    return [data[position] for position in positions]


def _copy_vlmeval_data(data: Any) -> Any:
    """Return a shallow copy of a VLMEvalKit data table or sequence."""
    if hasattr(data, "copy"):
        return data.copy()
    if isinstance(data, tuple):
        return tuple(data)
    if isinstance(data, list):
        return [dict(item) if isinstance(item, dict) else item for item in data]
    return data


def _load_vlmeval_result_preserving_prediction_strings(
    result_file: str,
    fallback_load: Callable[[str], Any],
) -> Any:
    """Load a result table without inferring generated predictions as numbers."""
    result_path = Path(result_file)
    result_suffix = result_path.suffix.lower()
    if not result_path.is_file() or result_suffix not in {".csv", ".tsv", ".xls", ".xlsx"}:
        return fallback_load(result_file)

    import pandas as pd

    read_kwargs: dict[str, object] = {"dtype": {"prediction": str}}
    if result_suffix == ".tsv":
        return pd.read_csv(result_path, sep="\t", **read_kwargs)
    if result_suffix == ".csv":
        return pd.read_csv(result_path, **read_kwargs)
    return pd.read_excel(result_path, **read_kwargs)


def _restore_serialized_prediction_strings(data: Any, result_file: str) -> Any:
    """Restore predictions that pandas' default NA parsing would otherwise erase."""
    if not hasattr(data, "columns") or "prediction" not in data.columns:
        return data

    result_path = Path(result_file)
    result_suffix = result_path.suffix.lower()
    if result_suffix not in {".csv", ".tsv", ".xls", ".xlsx"} or not result_path.is_file():
        return data

    import pandas as pd

    read_kwargs: dict[str, object] = {
        "usecols": ["prediction"],
        "keep_default_na": False,
        "dtype": {"prediction": str},
    }
    if result_suffix == ".tsv":
        serialized_predictions = pd.read_csv(result_path, sep="\t", **read_kwargs)
    elif result_suffix == ".csv":
        serialized_predictions = pd.read_csv(result_path, **read_kwargs)
    else:
        serialized_predictions = pd.read_excel(result_path, **read_kwargs)

    if _data_length(serialized_predictions) != _data_length(data):
        raise ValueError(
            "VLMEval result changed row count while restoring serialized predictions: "
            f"{_data_length(serialized_predictions)} != {_data_length(data)} for {result_file!r}."
        )

    restored_data = data.copy()
    restored_data["prediction"] = serialized_predictions["prediction"].tolist()
    return restored_data


def _raw_row_to_dict(row: Any) -> dict[str, object]:
    """Return raw row fields without manifest string conversion."""
    if hasattr(row, "to_dict"):
        return dict(row.to_dict())
    if isinstance(row, dict):
        return dict(row)
    return {
        "index": _line_get(row, "index"),
        "prediction": _line_get(row, "prediction"),
    }


def _coerce_value_for_pandas_column(data: Any, column: str, value: object) -> object:
    """Return a value compatible with a pandas destination column dtype."""
    if _is_missing_value(value):
        return value
    try:
        dtype_name = str(data[column].dtype).lower()
    except (AttributeError, KeyError, TypeError):
        return value
    if dtype_name in {"str", "string"} or "string" in dtype_name:
        return str(value)
    return value


def _assign_data_row_fields_by_index(data: Any, row_dict: dict[str, object]) -> None:
    """Assign one shard prediction row into the merged full-data table."""
    row_index = row_dict.get("index")
    if row_index is None:
        raise ValueError("Cannot merge VLMEval shard row without an index field.")

    if hasattr(data, "columns") and hasattr(data, "loc") and hasattr(data, "index"):
        if "index" not in data.columns:
            raise ValueError("Cannot merge VLMEval shard result into data without an index column.")
        matched_labels = data.index[data["index"] == row_index].tolist()
        if not matched_labels:
            try:
                if row_index in data.index:
                    matched_labels = [row_index]
            except TypeError:
                pass
        if not matched_labels:
            raise ValueError(f"VLMEval shard result index {row_index!r} is missing from the merged data.")
        target_label = matched_labels[0]
        for column, value in row_dict.items():
            if column == "image":
                continue
            if column not in data.columns:
                data[column] = None
            data.at[target_label, column] = _coerce_value_for_pandas_column(data, column, value)
        return

    if isinstance(data, list):
        for target_row in data:
            if not isinstance(target_row, dict) or target_row.get("index") != row_index:
                continue
            for column, value in row_dict.items():
                if column != "image":
                    target_row[column] = value
            return
    raise TypeError(f"Unsupported VLMEval data type for shard merge: {type(data)!r}.")


def _missing_prediction_indices(data: Any) -> list[object]:
    """Return row indices that have no merged prediction."""
    if hasattr(data, "columns") and "prediction" in data.columns:
        missing_indices: list[object] = []
        for position in range(_data_length(data)):
            row = _get_data_row(data, position)
            prediction = _line_get(row, "prediction")
            if _is_missing_value(prediction):
                missing_indices.append(_line_get(row, "index", position))
        return missing_indices
    if hasattr(data, "columns"):
        return [_line_get(_get_data_row(data, position), "index", position) for position in range(_data_length(data))]
    if isinstance(data, list):
        missing_indices = []
        for position, row in enumerate(data):
            if not isinstance(row, dict):
                missing_indices.append(position)
                continue
            if "prediction" not in row or _is_missing_value(row["prediction"]):
                missing_indices.append(row.get("index", position))
        return missing_indices
    return []


def _drop_heavy_result_columns(data: Any) -> Any:
    """Drop media payload columns before writing VLMEval-compatible prediction files."""
    if hasattr(data, "columns") and "image" in data.columns:
        return data.drop(columns=["image"])
    if isinstance(data, list):
        return [
            {key: value for key, value in row.items() if key != "image"} if isinstance(row, dict) else row
            for row in data
        ]
    return data


def _benchmark_requires_contiguous_result_indices(benchmark: Mapping[str, Any] | None) -> bool:
    """Return whether the scorer assumes the result index column is 0..N-1."""
    if benchmark is None:
        return False
    markers = {
        str(benchmark.get("name", "")),
        str(benchmark.get("dataset_name", "")),
        str(benchmark.get("dataset_class", benchmark.get("class", ""))),
    }
    normalized_markers = {marker.lower().replace("-", "_") for marker in markers if marker}
    return any(marker.startswith("mvbench") for marker in normalized_markers)


def _renumber_result_index_column(data: Any) -> Any:
    """Return result data with a contiguous index column for subset-unaware scorers."""
    copied_data = _copy_vlmeval_data(data)
    if hasattr(copied_data, "columns") and "index" in copied_data.columns:
        if "original_index" not in copied_data.columns:
            copied_data["original_index"] = copied_data["index"]
        copied_data["index"] = list(range(_data_length(copied_data)))
        return copied_data
    if isinstance(copied_data, list):
        renumbered_rows: list[Any] = []
        for position, row in enumerate(copied_data):
            if not isinstance(row, dict):
                renumbered_rows.append(row)
                continue
            renumbered_row = dict(row)
            if "original_index" not in renumbered_row:
                renumbered_row["original_index"] = renumbered_row.get("index", position)
            renumbered_row["index"] = position
            renumbered_rows.append(renumbered_row)
        return renumbered_rows
    return copied_data


def _stabilize_pandas_na_like_prediction_cells(data: Any) -> Any:
    """Keep generated answers as strings when pandas would otherwise parse them as missing."""

    def stabilize(value: object) -> object:
        if not isinstance(value, str) or value not in _VLMEVAL_PANDAS_NA_LIKE_PREDICTIONS:
            return value
        if value == "":
            return _VLMEVAL_EMPTY_PREDICTION_CELL
        return f" {value}"

    if hasattr(data, "columns") and "prediction" in data.columns:
        predictions = data["prediction"].tolist()
        if not any(isinstance(value, str) and value in _VLMEVAL_PANDAS_NA_LIKE_PREDICTIONS for value in predictions):
            return data
        copied_data = _copy_vlmeval_data(data)
        copied_data["prediction"] = [stabilize(value) for value in predictions]
        return copied_data
    if isinstance(data, list):
        if not any(
            isinstance(row, dict)
            and isinstance(row.get("prediction"), str)
            and row["prediction"] in _VLMEVAL_PANDAS_NA_LIKE_PREDICTIONS
            for row in data
        ):
            return data
        stabilized_rows: list[Any] = []
        for row in data:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("prediction"), str)
                or row["prediction"] not in _VLMEVAL_PANDAS_NA_LIKE_PREDICTIONS
            ):
                stabilized_rows.append(row)
                continue
            stabilized_row = dict(row)
            stabilized_row["prediction"] = stabilize(row["prediction"])
            stabilized_rows.append(stabilized_row)
        return stabilized_rows
    return data


def _prepare_merged_result_data_for_scoring(data: Any, benchmark: Mapping[str, Any] | None) -> Any:
    """Apply benchmark-specific result table fixes before VLMEvalKit scoring."""
    if _benchmark_requires_contiguous_result_indices(benchmark):
        data = _renumber_result_index_column(data)
    return _stabilize_pandas_na_like_prediction_cells(data)


def _merge_vlmeval_shard_results(
    *,
    full_data: Any,
    shard_result_files: list[str],
    merged_result_file: str,
    benchmark: Mapping[str, Any] | None = None,
) -> str:
    """Merge rank-local VLMEvalKit result files into one full prediction file."""
    from vlmeval.smp import dump, load

    merged_data = _copy_vlmeval_data(full_data)
    for shard_result_file in shard_result_files:
        shard_data = _load_vlmeval_result_preserving_prediction_strings(shard_result_file, load)
        shard_data = _restore_serialized_prediction_strings(shard_data, shard_result_file)
        for position in range(_data_length(shard_data)):
            _assign_data_row_fields_by_index(merged_data, _raw_row_to_dict(_get_data_row(shard_data, position)))

    missing_indices = _missing_prediction_indices(merged_data)
    if missing_indices:
        missing_index_preview = [
            index.item() if isinstance(index, np.generic) else index for index in missing_indices[:5]
        ]
        raise ValueError(
            f"VLMEval shard merge left {len(missing_indices)} rows without predictions: {missing_index_preview}"
        )

    result_data = _prepare_merged_result_data_for_scoring(_drop_heavy_result_columns(merged_data), benchmark)
    dump(result_data, merged_result_file)
    return merged_result_file


def _json_safe_manifest_value(value: object, *, max_string_length: int = 512) -> object:
    """Convert row fields to compact JSON-safe manifest values."""
    if _is_missing_value(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str) and len(value) > max_string_length:
            return f"{value[:max_string_length]}...<len={len(value)}>"
        return value
    value_text = str(value)
    if len(value_text) > max_string_length:
        return f"{value_text[:max_string_length]}...<len={len(value_text)}>"
    return value_text


def _row_to_manifest_dict(row: Any) -> dict[str, object]:
    """Return compact scalar fields for manifest hashing and debugging."""
    if hasattr(row, "to_dict"):
        row_dict = row.to_dict()
    elif isinstance(row, dict):
        row_dict = row
    else:
        row_dict = {"value": row}
    return {str(key): _json_safe_manifest_value(value) for key, value in row_dict.items()}


def _row_manifest_entry(
    data: Any,
    position: int,
    *,
    source_position: int | None = None,
) -> dict[str, object]:
    """Return one replay/debug entry for a selected VLMEvalKit row."""
    raw_row = _get_data_row(data, position)
    row_dict = _row_to_manifest_dict(raw_row)
    if hasattr(raw_row, "to_dict"):
        exact_row = raw_row.to_dict()
    elif isinstance(raw_row, dict):
        exact_row = raw_row
    else:
        exact_row = {"value": raw_row}
    identity_index = source_position if source_position is not None else _get_data_index(data, position)
    # Pandas RangeIndex returns Python ``int`` values, while positional
    # subsetting materializes the same indices as ``numpy.int64``. Bind the
    # logical integer index so selection/cache container changes cannot alter
    # an otherwise identical row identity.
    if isinstance(identity_index, np.integer):
        identity_index = int(identity_index)
    exact_identity = {
        "index": identity_index,
        "row": exact_row,
    }
    row_payload = _encode_prepared_dataset_data_json(exact_identity).encode("utf-8")
    id_fields = {
        key: row_dict[key]
        for key in ("index", "id", "question_id", "qid", "image_id", "video_id", "task", "split")
        if key in row_dict
    }
    return {
        "position": int(position),
        "index": _json_safe_manifest_value(identity_index),
        # Debug fields above remain compact, while this digest binds the exact
        # untruncated row and DataFrame/list index through the strict cache codec.
        "row_hash": hashlib.sha256(b"cosmos3-vlmeval-row-identity-v2\0" + row_payload).hexdigest(),
        "ids": id_fields,
    }


def _load_subset_manifest_positions(manifest_path: Path) -> list[int]:
    """Load replay positions from a previously written tokenizer VLMEval subset manifest."""
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    positions = manifest.get("positions")
    if positions is None:
        positions = [row["position"] for row in manifest.get("rows", [])]
    return _validated_subset_positions(positions, source=str(manifest_path))


def _validated_subset_positions(value: object, *, source: str) -> list[int]:
    """Validate exact integer subset positions received from one trusted source."""
    if not isinstance(value, list) or not all(type(position) is int for position in value):
        raise ValueError(f"VLMEval subset positions from {source} are invalid.")
    return list(value)


def _write_json_atomic(output_path: Path, payload: Mapping[str, object]) -> None:
    """Atomically commit one JSON payload on the shared evaluation filesystem."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with temp_path.open("w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, allow_nan=False, indent=2, sort_keys=True)
            output_file.write("\n")
        temp_path.replace(output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _write_subset_manifest(
    *,
    manifest_path: Path,
    dataset: Any,
    benchmark: dict[str, Any],
    original_data: Any,
    positions: list[int],
    selection_strategy: str,
    sample_seed: int | None,
    source_manifest_path: str | None,
) -> dict[str, Any]:
    """Write the exact row subset selected for one tokenizer-online VLMEval benchmark."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_name = str(getattr(dataset, "dataset_name", benchmark.get("dataset_name", benchmark.get("name", ""))))
    manifest: dict[str, Any] = {
        "version": _VLMEVAL_SUBSET_MANIFEST_VERSION,
        "dataset_name": dataset_name,
        "benchmark_name": str(benchmark.get("name", dataset_name)),
        "dataset_class": benchmark.get("dataset_class", benchmark.get("class")),
        "sample_strategy": selection_strategy,
        "sample_seed": sample_seed,
        "max_samples": benchmark.get("max_samples", benchmark.get("limit")),
        "source_manifest_path": source_manifest_path,
        "original_num_rows": _data_length(original_data),
        "selected_num_rows": len(positions),
        "positions": [int(position) for position in positions],
        "rows": [_row_manifest_entry(original_data, position) for position in positions],
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _validated_executed_subset_rows(manifest: Mapping[str, object], selected_data: Any) -> list[dict[str, object]]:
    """Recompute and validate every published row identity from the rows actually evaluated."""
    positions = _validated_subset_positions(manifest.get("positions"), source="the executed subset manifest")
    if _data_length(selected_data) != len(positions):
        raise ValueError(
            "VLMEval executed subset manifest does not cover the final evaluated rows: "
            f"{len(positions)} != {_data_length(selected_data)}."
        )
    expected_rows: list[dict[str, object]] = []
    for selected_position, source_position in enumerate(positions):
        original_sequence_position = source_position if not hasattr(selected_data, "iloc") else None
        expected_row = _row_manifest_entry(
            selected_data,
            selected_position,
            source_position=original_sequence_position,
        )
        expected_row["position"] = source_position
        expected_rows.append(expected_row)
    observed_rows = manifest.get("rows")
    if observed_rows != expected_rows:
        raise ValueError("VLMEval executed subset manifest row identities differ from the final evaluated rows.")
    return expected_rows


def _subset_sample_identity_sha256(manifest: Mapping[str, object], *, selected_data: Any) -> str:
    """Hash recomputed selected rows without binding machine-local replay paths."""
    if manifest.get("version") != _VLMEVAL_SUBSET_MANIFEST_VERSION:
        raise ValueError(
            f"VLMEval executed subset manifest uses an unsupported row-identity version: {manifest.get('version')!r}."
        )
    positions = _validated_subset_positions(manifest.get("positions"), source="the executed subset manifest")
    if len(set(positions)) != len(positions):
        raise ValueError("VLMEval executed subset manifest contains duplicate positions.")
    rows = _validated_executed_subset_rows(manifest, selected_data)
    for position, row in zip(positions, rows, strict=True):
        if not isinstance(row, dict) or row.get("position") != position:
            raise ValueError("VLMEval executed subset manifest has an out-of-order row identity.")
        if re.fullmatch(r"[0-9a-f]{64}", str(row.get("row_hash", ""))) is None:
            raise ValueError("VLMEval executed subset manifest has an invalid row hash.")
    selected_num_rows = manifest.get("selected_num_rows")
    original_num_rows = manifest.get("original_num_rows")
    if selected_num_rows != len(positions):
        raise ValueError("VLMEval executed subset manifest has an invalid selected-row count.")
    if (
        isinstance(original_num_rows, bool)
        or not isinstance(original_num_rows, int)
        or original_num_rows < len(positions)
        or any(position < 0 or position >= original_num_rows for position in positions)
    ):
        raise ValueError("VLMEval executed subset manifest has invalid source coverage.")
    sample_identity: dict[str, object] = {
        "version": manifest.get("version"),
        "dataset_name": manifest.get("dataset_name"),
        "benchmark_name": manifest.get("benchmark_name"),
        "dataset_class": manifest.get("dataset_class"),
        "original_num_rows": original_num_rows,
        "selected_num_rows": selected_num_rows,
        "positions": positions,
        "rows": rows,
    }
    return _sha256_bytes(_json_payload_bytes(sample_identity))


def _validated_generation_media_identity(value: object) -> list[dict[str, object]]:
    """Validate the ordered media identities captured immediately before one generation."""
    if not isinstance(value, list) or not value:
        raise ValueError("VLMEval generation record has no media-content identity.")
    identities: list[dict[str, object]] = []
    for ordinal, raw_identity in enumerate(value):
        if not isinstance(raw_identity, dict):
            raise TypeError("VLMEval generation media identity must be a JSON object.")
        identity = dict(raw_identity)
        if identity.get("ordinal") != ordinal or identity.get("media_type") not in {"image", "video"}:
            raise ValueError("VLMEval generation media identity has invalid order or type metadata.")
        if re.fullmatch(r"[0-9a-f]{64}", str(identity.get("content_sha256", ""))) is None:
            raise ValueError("VLMEval generation media identity has an invalid content digest.")
        num_bytes = identity.get("num_bytes")
        if type(num_bytes) is not int or num_bytes <= 0:
            raise ValueError("VLMEval generation media identity has an invalid byte count.")
        identities.append(identity)
    return identities


def _build_executed_media_manifest(
    *,
    dataset_name: str,
    subset_manifest: Mapping[str, object],
    selected_data: Any,
    generation_records: list[dict[str, object]],
) -> dict[str, object]:
    """Bind every evaluated row to the ordered media bytes observed immediately before inference."""
    subset_rows = _validated_executed_subset_rows(subset_manifest, selected_data)
    records_by_position: dict[int, dict[str, object]] = {}
    for record in generation_records:
        selected_position = record.get("selected_position")
        if type(selected_position) is not int or selected_position < 0 or selected_position >= len(subset_rows):
            raise ValueError("VLMEval generation record has an invalid selected-row position.")
        if selected_position in records_by_position:
            raise ValueError(f"VLMEval generation records duplicate selected row {selected_position}.")
        records_by_position[selected_position] = record
    if set(records_by_position) != set(range(len(subset_rows))):
        raise ValueError("VLMEval media-content identities do not cover every evaluated row exactly once.")

    media_rows: list[dict[str, object]] = []
    for selected_position, subset_row in enumerate(subset_rows):
        media_rows.append(
            {
                "selected_position": selected_position,
                "source_position": subset_row["position"],
                "row_hash": subset_row["row_hash"],
                "media": _validated_generation_media_identity(
                    records_by_position[selected_position].get("media_content_identity")
                ),
            }
        )
    manifest: dict[str, object] = {
        "version": _VLMEVAL_MEDIA_MANIFEST_VERSION,
        "dataset_name": dataset_name,
        "selected_num_rows": len(media_rows),
        "rows": media_rows,
    }
    manifest["identity_sha256"] = _sha256_bytes(_json_payload_bytes(manifest))
    return manifest


def _resolve_subset_manifest_replay_path(benchmark: dict[str, Any]) -> str | None:
    """Return the configured replay manifest path, if any."""
    replay_path = benchmark.get("replay_subset_manifest_path", benchmark.get("subset_manifest_path"))
    if replay_path is None:
        return None
    return str(replay_path)


def _select_subset_positions(
    *,
    original_num_rows: int,
    max_samples: int | None,
    sample_strategy: str,
    sample_seed: int,
) -> list[int] | None:
    """Select deterministic row positions for a tokenizer-online VLMEval subset."""
    if max_samples is None:
        return None
    if max_samples <= 0:
        return None
    if original_num_rows <= max_samples:
        return list(range(original_num_rows))
    if sample_strategy == "random":
        rng = np.random.RandomState(sample_seed)
        sampled = rng.choice(original_num_rows, size=max_samples, replace=False)
        return [int(position) for position in sampled.tolist()]
    return list(range(max_samples))


def _apply_dataset_subset(
    dataset: Any,
    benchmark: dict[str, Any],
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any] | None:
    """Apply and optionally persist the exact subset selected for a VLMEvalKit dataset."""
    data = getattr(dataset, "data", None)
    if data is None:
        return None

    original_num_rows = _data_length(data)
    replay_positions = benchmark.get("_replay_subset_positions")
    replay_path: str | None = None
    if replay_positions is not None:
        positions = _validated_subset_positions(replay_positions, source="the rank-0 collective")
        selection_strategy = "authenticated_manifest"
        sample_seed = None
    elif (replay_path := _resolve_subset_manifest_replay_path(benchmark)) is not None:
        positions = _load_subset_manifest_positions(Path(replay_path).expanduser())
        selection_strategy = "manifest"
        sample_seed = None
    else:
        max_samples = benchmark.get("max_samples", benchmark.get("limit"))
        max_samples = int(max_samples) if max_samples is not None else None
        selection_strategy = str(benchmark.get("sample_strategy", "head")).lower()
        sample_seed = int(benchmark.get("sample_seed", 0))
        positions = _select_subset_positions(
            original_num_rows=original_num_rows,
            max_samples=max_samples,
            sample_strategy=selection_strategy,
            sample_seed=sample_seed,
        )
        if positions is None and bool(benchmark.get("write_subset_manifest", False)):
            positions = list(range(original_num_rows))
            selection_strategy = "full"

    if positions is None:
        return None
    invalid_positions = [position for position in positions if position < 0 or position >= original_num_rows]
    if invalid_positions:
        raise ValueError(
            f"VLMEval subset positions are outside dataset bounds: "
            f"{invalid_positions[:5]} for {original_num_rows} rows."
        )

    dataset.data = _select_data_positions(data, positions)
    configured_manifest_path = benchmark.get("write_subset_manifest_path", benchmark.get("output_subset_manifest_path"))
    if configured_manifest_path is not None:
        manifest_path = Path(str(configured_manifest_path)).expanduser()
    if manifest_path is None or benchmark.get("write_subset_manifest", True) is False:
        return None
    return _write_subset_manifest(
        manifest_path=manifest_path,
        dataset=dataset,
        benchmark=benchmark,
        original_data=data,
        positions=positions,
        selection_strategy=selection_strategy,
        sample_seed=sample_seed,
        source_manifest_path=replay_path,
    )


def _apply_dataset_sample_limit(dataset: Any, benchmark: dict[str, Any]) -> None:
    """Limit a VLMEval dataset to a small deterministic subset when configured."""
    _apply_dataset_subset(dataset, benchmark)


def build_vlmeval_dataset(benchmark: str | dict[str, Any]) -> Any:
    """Build a VLMEvalKit dataset from a tokenizer-side benchmark config."""
    _install_vlmeval_optional_dependency_stubs()
    import vlmeval.dataset as vlmeval_dataset

    _install_vlmeval_safe_literal_parsers()
    benchmark_config = _normalize_benchmark(benchmark)
    dataset_name = str(benchmark_config["dataset_name"])
    dataset_kwargs = dict(benchmark_config.get("dataset_kwargs", {}))
    dataset_class = benchmark_config.get("dataset_class", benchmark_config.get("class"))
    dataset: Any

    if dataset_class is not None:
        if not hasattr(vlmeval_dataset, str(dataset_class)):
            raise ValueError(f"VLMEval dataset class {dataset_class!r} is not available.")
        cls = getattr(vlmeval_dataset, str(dataset_class))
        if "dataset" not in dataset_kwargs and _callable_accepts_keyword(cls.__init__, "dataset"):
            dataset_kwargs["dataset"] = dataset_name
        dataset = cls(**_filter_kwargs_for_callable(cls.__init__, dataset_kwargs))
    else:
        dataset = vlmeval_dataset.build_dataset(dataset_name, **dataset_kwargs)

    if dataset is None:
        raise ValueError(f"VLMEval dataset {dataset_name!r} could not be built.")
    if not bool(benchmark_config.get("_skip_subset_limit", False)):
        _apply_dataset_sample_limit(dataset, benchmark_config)
    return dataset


def _prepared_dataset_cache_fingerprint(benchmark: dict[str, Any]) -> str:
    """Return a stable cache key for one materialized benchmark subset."""
    replay_path = _resolve_subset_manifest_replay_path(benchmark)
    replay_identity: dict[str, object] | None = None
    if replay_path is not None:
        expanded_replay_path = Path(replay_path).expanduser()
        replay_identity = {"path": str(expanded_replay_path)}
        if expanded_replay_path.is_file():
            replay_identity["sha256"] = hashlib.sha256(expanded_replay_path.read_bytes()).hexdigest()
        else:
            replay_identity["sha256"] = None

    fingerprint_payload = {
        "cache_version": _VLMEVAL_PREPARED_DATASET_CACHE_VERSION,
        "dataset_name": benchmark.get("dataset_name"),
        "dataset_class": benchmark.get("dataset_class", benchmark.get("class")),
        "dataset_kwargs": benchmark.get("dataset_kwargs", {}),
        "max_samples": benchmark.get("max_samples", benchmark.get("limit")),
        "sample_strategy": benchmark.get("sample_strategy", "head"),
        "sample_seed": benchmark.get("sample_seed", 0),
        "replay_manifest": replay_identity,
        "vlmeval_metric_ref": os.environ.get("TOKENIZER_VLMEVAL_METRIC_REF"),
        "revision": benchmark.get("prepared_cache_revision"),
    }
    serialized_payload = json.dumps(
        fingerprint_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(serialized_payload.encode("utf-8")).hexdigest()


def _prepared_dataset_cache_dir(
    *,
    benchmark: dict[str, Any],
    output_root: Path,
    cache_root: str | Path | None,
) -> tuple[Path, str]:
    """Return the shared prepared-dataset cache directory and fingerprint."""
    resolved_cache_root = Path(cache_root).expanduser() if cache_root is not None else output_root
    fingerprint = _prepared_dataset_cache_fingerprint(benchmark)
    cache_dir = (
        resolved_cache_root
        / _VLMEVAL_PREPARED_DATASET_CACHE_DIRNAME
        / f"v{_VLMEVAL_PREPARED_DATASET_CACHE_VERSION}"
        / fingerprint
    )
    return cache_dir, fingerprint


def _bounded_string_list(value: object, *, field_name: str, scalar_as_singleton: bool) -> list[str]:
    """Parse one eval-consumed field without executing it and enforce bounded string contents."""
    if isinstance(value, np.ndarray):
        parsed: object = value.tolist()
    elif isinstance(value, (list, tuple)):
        parsed = value
    elif isinstance(value, str):
        if len(value) > 1_048_576:
            raise ValueError(f"VLMEval field {field_name!r} is too large to parse safely.")
        try:
            literal_value = ast.literal_eval(value)
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            if not scalar_as_singleton:
                raise ValueError(f"VLMEval field {field_name!r} is not a literal string list.") from None
            parsed = [value]
        else:
            parsed = literal_value if isinstance(literal_value, (list, tuple)) else [value]
    else:
        if not scalar_as_singleton:
            raise TypeError(f"VLMEval field {field_name!r} has unsupported type {type(value)!r}.")
        parsed = [value]
    if not isinstance(parsed, (list, tuple)):
        raise TypeError(f"VLMEval field {field_name!r} did not resolve to a sequence.")
    if len(parsed) > 256:
        raise ValueError(f"VLMEval field {field_name!r} contains too many values: {len(parsed)}.")
    string_values = [str(item) for item in parsed]
    if any(len(item) > 65_536 for item in string_values):
        raise ValueError(f"VLMEval field {field_name!r} contains an oversized string value.")
    return string_values


def _canonicalize_dataset_string_list_column(
    dataset: Any,
    *,
    column: str,
    scalar_as_singleton: bool,
) -> None:
    """Replace one dangerous source column with a canonical list literal."""
    data = getattr(dataset, "data", None)
    if hasattr(data, "columns"):
        if column not in data.columns:
            raise ValueError(f"VLMEval dataset {getattr(dataset, 'dataset_name', '')!r} has no {column!r} column.")
        data[column] = [
            repr(_bounded_string_list(value, field_name=column, scalar_as_singleton=scalar_as_singleton))
            for value in data[column].tolist()
        ]
        return
    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict) or column not in row:
                raise ValueError(f"VLMEval dataset row has no {column!r} field.")
            row[column] = repr(
                _bounded_string_list(row[column], field_name=column, scalar_as_singleton=scalar_as_singleton)
            )
        return
    raise TypeError(f"VLMEval dataset has unsupported data type for {column!r} canonicalization: {type(data)!r}.")


def _canonicalize_vlmeval_eval_fields(dataset: Any, benchmark: Mapping[str, object]) -> None:
    """Neutralize source strings that the pinned VLMEval fork later passes to native ``eval``."""
    dataset_class = benchmark.get("dataset_class", benchmark.get("class"))
    dataset_class_identity = _prepared_dataset_class_identity(type(dataset))
    if dataset_class == "ImageVQADataset" or dataset_class_identity == "vlmeval.dataset.image_vqa.ImageVQADataset":
        _canonicalize_dataset_string_list_column(dataset, column="answer", scalar_as_singleton=True)
    elif dataset_class in {"VideoMME", "MVBench"} or dataset_class_identity in {
        "vlmeval.dataset.videomme.VideoMME",
        "vlmeval.dataset.mvbench.MVBench",
    }:
        _canonicalize_dataset_string_list_column(dataset, column="candidates", scalar_as_singleton=False)


def _prepared_dataset_cache_key(cache_dir: Path) -> str:
    """Return the process-local trust-ledger key for one cache directory."""
    return str(cache_dir.expanduser().absolute())


def _sha256_bytes(payload: bytes) -> str:
    """Return the lowercase SHA-256 digest for one immutable byte buffer."""
    return hashlib.sha256(payload).hexdigest()


def _json_payload_bytes(payload: Mapping[str, object]) -> bytes:
    """Encode one deterministic JSON document without non-standard numeric values."""
    serialized = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        indent=2,
        sort_keys=True,
    )
    return f"{serialized}\n".encode("utf-8")


def _sha256_as_exact_float(digest: str) -> float:
    """Encode the first 52 digest bits exactly for compact W&B compatibility checks."""
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"Expected a lowercase SHA-256 digest, got {digest!r}.")
    return float(int(digest[:13], 16))


def _git_tracked_diff_sha256(root: Path) -> str:
    """Hash one checkout's tracked binary diff without materializing it in Python memory."""
    digest_result = subprocess.run(
        [
            "bash",
            "-o",
            "pipefail",
            "-c",
            'git -C "$1" diff --binary HEAD -- . | sha256sum',
            "vlmeval-git-diff-sha256",
            str(root),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=30,
    )
    digest_fields = digest_result.stdout.strip().split()
    if (
        digest_result.returncode != 0
        or len(digest_fields) != 2
        or digest_fields[1] != "-"
        or re.fullmatch(r"[0-9a-f]{64}", digest_fields[0]) is None
    ):
        raise RuntimeError(f"Could not hash dirty VLMEval checkout diff for {root}.")
    return digest_fields[0]


def _git_checkout_identity(path: Path) -> dict[str, object]:
    """Return bounded commit and dirty-state identity for the checkout containing ``path``."""
    checkout_path = path if path.is_dir() else path.parent
    root_result = subprocess.run(
        ["git", "-C", str(checkout_path), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if root_result.returncode != 0:
        return {"path": str(path), "git_commit": None, "git_dirty": None}
    root = Path(root_result.stdout.strip())
    commit_result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    status_result = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    commit = commit_result.stdout.strip() if commit_result.returncode == 0 else None
    dirty = bool(status_result.stdout.strip()) if status_result.returncode == 0 else None
    identity: dict[str, object] = {
        "path": str(path),
        "git_root": str(root),
        "git_commit": commit,
        "git_dirty": dirty,
    }
    if dirty:
        tracked_diff_sha256 = _git_tracked_diff_sha256(root)
        untracked_result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if untracked_result.returncode != 0:
            raise RuntimeError(f"Could not capture dirty VLMEval checkout provenance for {root}.")
        identity["tracked_diff_sha256"] = tracked_diff_sha256
        untracked_manifest: list[dict[str, object]] = []
        for raw_relative_path in untracked_result.stdout.split(b"\0"):
            if not raw_relative_path:
                continue
            relative_path = os.fsdecode(raw_relative_path)
            untracked_path = root / relative_path
            if not untracked_path.is_file() or untracked_path.suffix.lower() not in {
                ".json",
                ".py",
                ".toml",
                ".yaml",
                ".yml",
            }:
                continue
            untracked_manifest.append(
                {
                    "path": relative_path,
                    "sha256": hashlib.sha256(untracked_path.read_bytes()).hexdigest(),
                    "size": untracked_path.stat().st_size,
                }
            )
        identity["untracked_source_manifest"] = sorted(untracked_manifest, key=lambda item: str(item["path"]))
    return identity


def _path_independent_code_object(code: CodeType) -> CodeType:
    """Return one recursively path-normalized Python code object."""
    normalized_constants = tuple(
        _path_independent_code_object(constant) if isinstance(constant, CodeType) else constant
        for constant in code.co_consts
    )
    return code.replace(co_consts=normalized_constants, co_filename="")


def _path_independent_code_sha256(code: CodeType) -> str:
    """Hash one loaded Python code object without machine-local source paths."""
    return hashlib.sha256(marshal.dumps(_path_independent_code_object(code))).hexdigest()


def _function_class_closure(function: Callable[..., object]) -> type:
    """Return the defining class required by a direct zero-argument ``super()`` call."""
    closure = getattr(function, "__closure__", None)
    free_variables = getattr(function, "__code__").co_freevars
    if closure is None or "__class__" not in free_variables:
        raise ValueError("VLMEval callable uses super() without an auditable __class__ closure.")
    class_cell = closure[free_variables.index("__class__")]
    try:
        defining_class = class_cell.cell_contents
    except ValueError as exc:
        raise ValueError("VLMEval callable has an empty __class__ closure for super() dispatch.") from exc
    if not isinstance(defining_class, type):
        raise TypeError("VLMEval callable has a non-class __class__ closure for super() dispatch.")
    return defining_class


def _direct_zero_arg_super_method_names(function: Callable[..., object]) -> list[str]:
    """Return directly dispatched ``super().method`` names and reject dynamic forms."""
    instructions = list(dis.get_instructions(function))
    function_globals = getattr(function, "__globals__", {})
    for name in set(getattr(function, "__code__").co_names):
        if name != "super" and function_globals.get(name) is builtins.super:
            raise ValueError("VLMEval callable uses an unsupported aliased super() dispatch.")

    matched_super_attribute_offsets: set[int] = set()
    method_names: list[str] = []
    for index, instruction in enumerate(instructions):
        if instruction.opname not in {"LOAD_GLOBAL", "LOAD_NAME"} or instruction.argval != "super":
            if (
                instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}
                and function_globals.get(str(instruction.argval)) is builtins
                and index + 1 < len(instructions)
                and instructions[index + 1].opname in {"LOAD_ATTR", "LOAD_METHOD"}
                and instructions[index + 1].argval == "super"
            ):
                raise ValueError("VLMEval callable uses an unsupported qualified super() dispatch.")
            continue
        resolved_super = function_globals.get("super", builtins.super)
        if resolved_super is not builtins.super:
            raise ValueError("VLMEval callable shadows super(), so dispatch cannot be attested statically.")

        cursor = index + 1
        if (
            cursor + 2 < len(instructions)
            and instructions[cursor].opname == "LOAD_DEREF"
            and instructions[cursor].argval == "__class__"
            and instructions[cursor + 1].opname == "LOAD_FAST"
            and instructions[cursor + 2].opname == "LOAD_SUPER_ATTR"
        ):
            method_instruction = instructions[cursor + 2]
            matched_super_attribute_offsets.add(method_instruction.offset)
            method_names.append(str(method_instruction.argval))
            continue

        if cursor < len(instructions) and instructions[cursor].opname == "PRECALL":
            if instructions[cursor].arg != 0:
                raise ValueError("VLMEval callable uses an unsupported argument-bearing super() dispatch.")
            cursor += 1
        if cursor >= len(instructions) or instructions[cursor].opname not in {
            "CALL",
            "CALL_FUNCTION",
            "CALL_METHOD",
        }:
            raise ValueError("VLMEval callable uses an unsupported dynamic super() form.")
        if instructions[cursor].arg != 0:
            raise ValueError("VLMEval callable uses an unsupported argument-bearing super() dispatch.")
        cursor += 1
        if cursor >= len(instructions) or instructions[cursor].opname not in {"LOAD_ATTR", "LOAD_METHOD"}:
            raise ValueError("VLMEval callable stores or forwards super() dynamically; provenance cannot attest it.")
        method_names.append(str(instructions[cursor].argval))

    unmatched_super_attributes = [
        instruction
        for instruction in instructions
        if instruction.opname == "LOAD_SUPER_ATTR" and instruction.offset not in matched_super_attribute_offsets
    ]
    if unmatched_super_attributes:
        raise ValueError("VLMEval callable uses an unsupported explicit or dynamic super() dispatch.")
    if method_names:
        _function_class_closure(function)
    return sorted(set(method_names))


def _resolve_super_method_state(
    bound_class: type,
    function: Callable[..., object],
    method_name: str,
    *,
    seen: set[int],
) -> dict[str, object]:
    """Resolve one direct zero-argument super dispatch relative to its defining class."""
    defining_class = _function_class_closure(function)
    try:
        defining_class_index = bound_class.__mro__.index(defining_class)
    except ValueError as exc:
        raise ValueError(
            "VLMEval callable's defining class is absent from the runtime owner MRO for super() dispatch."
        ) from exc
    owner = next(
        (base for base in bound_class.__mro__[defining_class_index + 1 :] if method_name in vars(base)),
        None,
    )
    if owner is None:
        raise ValueError(f"VLMEval super() dispatch could not resolve class attribute {method_name!r}.")
    value = vars(owner)[method_name]
    if isinstance(value, (classmethod, staticmethod)):
        value = value.__func__
    if inspect.isfunction(value) or inspect.ismethod(value):
        encoded_value = _callable_executable_state(
            value,
            seen=seen,
            owner_class=bound_class,
            include_bound_instance_state=False,
        )
    else:
        encoded_value = _callable_state_value(value, seen=seen)
    return {
        "defining_class": f"{defining_class.__module__}.{defining_class.__qualname__}",
        "owner": f"{owner.__module__}.{owner.__qualname__}",
        "value": encoded_value,
    }


def _callable_state_value(value: object, *, seen: set[int]) -> object:
    """Encode executable Python state with an exact, non-pickle JSON grammar."""
    if value is builtins.super:
        raise ValueError("VLMEval callable uses an unsupported aliased super() dispatch.")
    if isinstance(value, np.generic):
        return _callable_state_value(value.item(), seen=seen)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"VLMEval callable state contains a non-finite float: {value}")
        return value
    if isinstance(value, bytes):
        return {"type": "bytes", "base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Path):
        return {"type": "path", "value": str(value)}
    if inspect.isfunction(value) or inspect.ismethod(value):
        return _callable_executable_state(value, seen=seen)

    value_id = id(value)
    if value_id in seen:
        raise ValueError(f"VLMEval callable state contains a cyclic value of type {type(value)!r}.")
    seen.add(value_id)
    try:
        if isinstance(value, (list, tuple)):
            return {
                "type": "tuple" if isinstance(value, tuple) else "list",
                "items": [_callable_state_value(item, seen=seen) for item in value],
            }
        if isinstance(value, (set, frozenset)):
            encoded_items = [_callable_state_value(item, seen=seen) for item in value]
            return {
                "type": "frozenset" if isinstance(value, frozenset) else "set",
                "items": sorted(encoded_items, key=lambda item: _json_payload_bytes({"item": item})),
            }
        if isinstance(value, Mapping):
            invalid_keys = [key for key in value if not isinstance(key, str)]
            if invalid_keys:
                raise TypeError(f"VLMEval callable state has non-string mapping keys: {invalid_keys!r}.")
            return {
                "type": "mapping",
                "items": [[key, _callable_state_value(value[key], seen=seen)] for key in sorted(value)],
            }
        if isinstance(value, ModuleType):
            module_path = getattr(value, "__file__", None)
            module_identity: dict[str, object] = {"type": "module", "name": value.__name__}
            if isinstance(module_path, str) and Path(module_path).is_file():
                module_bytes = Path(module_path).read_bytes()
                module_identity["source_sha256"] = hashlib.sha256(module_bytes).hexdigest()
                module_identity["source_size"] = len(module_bytes)
            return module_identity
        if isinstance(value, type):
            return {"type": "class", "module": value.__module__, "qualname": value.__qualname__}
        if isinstance(value, re.Pattern):
            return {"type": "regex", "pattern": value.pattern, "flags": value.flags}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("VLMEval callable state does not support object-dtype arrays.")
            array = np.ascontiguousarray(value)
            return {
                "type": "numpy_array",
                "dtype": array.dtype.str,
                "shape": [int(size) for size in array.shape],
                "content_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
        if hasattr(value, "__dict__"):
            state = vars(value)
            return {
                "type": "object",
                "class": f"{type(value).__module__}.{type(value).__qualname__}",
                "state": _callable_state_value(state, seen=seen),
            }
    finally:
        seen.remove(value_id)
    raise TypeError(f"VLMEval callable state has an unsupported value type: {type(value)!r}.")


def _callable_closure_state(function: Callable[..., object], *, seen: set[int]) -> list[list[object]]:
    """Bind one function's closure cells to their exact current values."""
    closure = getattr(function, "__closure__", None)
    free_variables = getattr(function, "__code__").co_freevars
    if closure is None:
        return []
    if len(closure) != len(free_variables):
        raise RuntimeError("VLMEval callable closure cells do not match its free variables.")
    state: list[list[object]] = []
    for name, cell in zip(free_variables, closure, strict=True):
        try:
            cell_value = cell.cell_contents
        except ValueError as exc:
            raise ValueError(f"VLMEval callable closure cell {name!r} is empty.") from exc
        state.append([name, _callable_state_value(cell_value, seen=seen)])
    return state


def _callable_executable_state(
    callable_object: Callable[..., object],
    *,
    seen: set[int],
    owner_class: type | None = None,
    include_bound_instance_state: bool = True,
) -> dict[str, object]:
    """Recursively bind one callable's code and every Python runtime dependency it reads."""
    function = getattr(callable_object, "__func__", callable_object)
    code = getattr(function, "__code__", None)
    if code is None:
        raise TypeError(f"VLMEval callable state has no Python code object: {callable_object!r}.")
    state: dict[str, object] = {
        "type": "callable",
        "module": str(getattr(function, "__module__", "")),
        "qualname": str(getattr(function, "__qualname__", "")),
        "code_sha256": _path_independent_code_sha256(code),
    }
    bound_self = getattr(callable_object, "__self__", None)
    runtime_owner_class = owner_class
    if bound_self is not None:
        runtime_owner_class = bound_self if isinstance(bound_self, type) else type(bound_self)
    if runtime_owner_class is not None:
        state["owner_class"] = f"{runtime_owner_class.__module__}.{runtime_owner_class.__qualname__}"
    function_id = id(function)
    if function_id in seen:
        state["recursive_reference"] = True
        return state

    seen.add(function_id)
    try:
        function_globals = getattr(function, "__globals__", {})
        referenced_globals = [
            [name, _callable_state_value(function_globals[name], seen=seen)]
            for name in sorted(set(code.co_names))
            if name in function_globals
        ]
        state.update(
            {
                "defaults": _callable_state_value(getattr(function, "__defaults__", None), seen=seen),
                "kwdefaults": _callable_state_value(getattr(function, "__kwdefaults__", None), seen=seen),
                "closure": _callable_closure_state(function, seen=seen),
                "referenced_globals": referenced_globals,
            }
        )
        if runtime_owner_class is not None:
            state["referenced_class_state"] = _bound_class_executable_state(
                runtime_owner_class,
                function,
                seen=seen,
            )
        if bound_self is not None and include_bound_instance_state:
            state["bound_instance_state"] = _callable_state_value(bound_self, seen=seen)
    finally:
        seen.remove(function_id)
    return state


def _score_parser_executable_state(score_parser: Callable[..., object]) -> dict[str, object]:
    """Bind parser defaults, closures, globals, and bound-object state actually used at runtime."""
    return _callable_executable_state(score_parser, seen=set())


def _bound_class_executable_state(
    bound_class: type,
    function: Callable[..., object],
    *,
    seen: set[int] | None = None,
) -> list[list[object]]:
    """Bind class attributes that one bound method's bytecode can read at runtime."""
    code = getattr(function, "__code__", None)
    if code is None:
        raise TypeError("VLMEval class-bound evaluator must expose a Python code object.")
    active_seen = set() if seen is None else seen
    super_method_names = _direct_zero_arg_super_method_names(function)
    state: list[list[object]] = []
    for name in sorted(set(code.co_names)):
        # The same name can also be read through self.method(), so retain the ordinary runtime dispatch state.
        if name == "super" and super_method_names:
            continue
        owner = next((base for base in bound_class.__mro__ if name in vars(base)), None)
        if owner is None:
            continue
        value = vars(owner)[name]
        if isinstance(value, (classmethod, staticmethod)):
            value = value.__func__
        if inspect.isfunction(value) or inspect.ismethod(value):
            encoded_value = _callable_executable_state(
                value,
                seen=active_seen,
                owner_class=bound_class,
                include_bound_instance_state=False,
            )
        else:
            encoded_value = _callable_state_value(value, seen=active_seen)
        state.append(
            [
                name,
                {
                    "owner": f"{owner.__module__}.{owner.__qualname__}",
                    "value": encoded_value,
                },
            ]
        )
    for method_name in super_method_names:
        state.append(
            [
                f"super().{method_name}",
                _resolve_super_method_state(
                    bound_class,
                    function,
                    method_name,
                    seen=active_seen,
                ),
            ]
        )
    return state


def _dataset_evaluate_bound_state(
    dataset_evaluate: Callable[..., object],
    *,
    dataset_instance: Any | None,
    prepared_data_sha256: str | None,
) -> dict[str, object]:
    """Bind the exact dataset instance state used by its bound evaluator."""
    callable_bound_self = getattr(dataset_evaluate, "__self__", None)
    dataset = dataset_instance if dataset_instance is not None else callable_bound_self
    if dataset is None:
        raise TypeError("VLMEval dataset.evaluate must be a bound dataset method.")
    if dataset_instance is not None:
        resolved_evaluate = getattr(dataset_instance, "evaluate", None)
        if getattr(resolved_evaluate, "__func__", resolved_evaluate) is not getattr(
            dataset_evaluate, "__func__", dataset_evaluate
        ):
            raise ValueError("VLMEval dataset evaluator does not belong to the attested dataset instance.")
    if isinstance(callable_bound_self, type):
        function = getattr(dataset_evaluate, "__func__", dataset_evaluate)
        return {
            "class": _prepared_dataset_class_identity(callable_bound_self),
            "state_adapter": "classmethod_referenced_state_v1",
            "state": _bound_class_executable_state(callable_bound_self, function),
            "prepared_data_sha256": prepared_data_sha256,
        }
    try:
        state_adapter = _prepared_dataset_state_adapter(type(dataset))
    except TypeError:
        raw_state = {name: value for name, value in vars(dataset).items() if name != "data"}
        state_adapter = "strict_runtime_object_v1"
        state = _callable_state_value(raw_state, seen=set())
    else:
        state = _serialize_prepared_dataset_state(dataset, state_adapter=state_adapter)
    if prepared_data_sha256 is None:
        data = getattr(dataset, "data", None)
        prepared_data_sha256 = _prepared_dataset_data_digest(data) if data is not None else None
    if prepared_data_sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", prepared_data_sha256) is None:
        raise ValueError("VLMEval dataset evaluator received an invalid prepared-data digest.")
    function = getattr(dataset_evaluate, "__func__", dataset_evaluate)
    return {
        "class": _prepared_dataset_class_identity(type(dataset)),
        "state_adapter": state_adapter,
        "state": state,
        "referenced_class_state": _bound_class_executable_state(type(dataset), function),
        "prepared_data_sha256": prepared_data_sha256,
    }


def _vlmeval_code_identity(
    *,
    infer_data_job: Any,
    infer_data_job_video: Any,
    score_parser: Callable[..., object] | None = None,
    dataset_evaluate: Callable[..., object] | None = None,
    dataset_evaluate_instance: Any | None = None,
    prepared_data_sha256: str | None = None,
    vlmeval_metric_root: str | None,
    vlmevalkit_path: str | None,
) -> dict[str, object]:
    """Bind online scores to the exact inference/scoring source used by this process."""
    candidate_paths: list[tuple[str, Path]] = []
    callable_implementations: list[dict[str, object]] = []
    for role, callable_object in (
        ("infer_data_job", infer_data_job),
        ("infer_data_job_video", infer_data_job_video),
        ("score_parser", score_parser),
        ("dataset_evaluate", dataset_evaluate),
        ("score_flatten", _flatten_numeric_scores),
        ("score_overall_fallback", _select_overall_score),
        ("score_validate", _validate_vlmeval_scores),
    ):
        if callable_object is None:
            continue
        source_path = inspect.getsourcefile(callable_object)
        if source_path is None:
            raise RuntimeError(f"Could not resolve the source file for VLMEval callable role {role!r}.")
        candidate_paths.append((role, Path(source_path).resolve()))
        function = getattr(callable_object, "__func__", callable_object)
        code = getattr(function, "__code__", None)
        if code is None:
            raise RuntimeError(f"Could not resolve the Python code object for VLMEval callable role {role!r}.")
        implementation: dict[str, object] = {
            "role": role,
            "module": str(getattr(function, "__module__", "")),
            "qualname": str(getattr(function, "__qualname__", "")),
            "code_sha256": _path_independent_code_sha256(code),
        }
        if role == "score_parser":
            implementation["executable_state"] = _score_parser_executable_state(callable_object)
        elif role == "dataset_evaluate":
            evaluator_owner_class = None
            if dataset_evaluate_instance is not None:
                evaluator_owner_class = (
                    dataset_evaluate_instance
                    if isinstance(dataset_evaluate_instance, type)
                    else type(dataset_evaluate_instance)
                )
            implementation["executable_state"] = _callable_executable_state(
                callable_object,
                seen=set(),
                owner_class=evaluator_owner_class,
                include_bound_instance_state=False,
            )
            implementation["bound_state"] = _dataset_evaluate_bound_state(
                callable_object,
                dataset_instance=dataset_evaluate_instance,
                prepared_data_sha256=prepared_data_sha256,
            )
        callable_implementations.append(implementation)

    source_files_by_path: dict[Path, dict[str, object]] = {}
    for role, path in candidate_paths:
        if not path.is_file():
            raise RuntimeError(f"VLMEval callable role {role!r} has no readable source file at {path}.")
        source_file = source_files_by_path.get(path)
        if source_file is None:
            source_file = {
                "path": str(path),
                "roles": [],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size": path.stat().st_size,
            }
            source_files_by_path[path] = source_file
        roles = source_file["roles"]
        if not isinstance(roles, list):
            raise TypeError("VLMEval source-file roles must be a list.")
        if role not in roles:
            roles.append(role)
    source_files = list(source_files_by_path.values())
    if not source_files:
        raise RuntimeError("Could not resolve any VLMEval inference or scorer source file for provenance.")

    checkout_paths = sorted(source_files_by_path, key=str)
    for configured_path in (vlmeval_metric_root, vlmevalkit_path):
        if configured_path is not None:
            checkout_paths.append(Path(configured_path).expanduser().resolve())
    checkouts: list[dict[str, object]] = []
    seen_checkouts: set[str] = set()
    for path in checkout_paths:
        checkout = _git_checkout_identity(path)
        checkout_key = str(checkout.get("git_root") or checkout.get("path"))
        if checkout_key in seen_checkouts:
            continue
        seen_checkouts.add(checkout_key)
        checkouts.append(checkout)
    identity: dict[str, object] = {
        "source_files": source_files,
        "callable_implementations": callable_implementations,
        "checkouts": checkouts,
    }
    stable_identity = {
        "source_files": sorted(
            ({"roles": sorted(item["roles"]), "sha256": item["sha256"], "size": item["size"]} for item in source_files),
            key=lambda item: (str(item["roles"]), str(item["sha256"]), int(item["size"])),
        ),
        "callable_implementations": sorted(
            callable_implementations,
            key=lambda item: (str(item["role"]), str(item["code_sha256"])),
        ),
        "checkouts": sorted(
            (
                {
                    "git_commit": item.get("git_commit"),
                    "git_dirty": item.get("git_dirty"),
                    "tracked_diff_sha256": item.get("tracked_diff_sha256"),
                    "untracked_source_manifest": item.get("untracked_source_manifest"),
                }
                for item in checkouts
            ),
            key=lambda item: json.dumps(item, allow_nan=False, separators=(",", ":"), sort_keys=True),
        ),
    }
    identity["identity_sha256"] = _sha256_bytes(_json_payload_bytes(stable_identity))
    return identity


def _vlmeval_generation_protocol_identity(
    *,
    benchmark: Mapping[str, object],
    adapter: Any,
    prepared_data_sha256: str | None,
    media_manifest_sha256: str,
) -> dict[str, object]:
    """Return the immutable per-benchmark generation protocol identity."""
    protocol: dict[str, object] = {
        "benchmark": _to_plain_config_value(dict(benchmark)),
        "prepared_data_sha256": prepared_data_sha256,
        "media_manifest_sha256": media_manifest_sha256,
        "max_new_tokens": int(adapter.max_new_tokens),
        "do_sample": bool(adapter.do_sample),
        "temperature": float(adapter.temperature),
        "thinking_mode": str(adapter.thinking_mode),
        "system_prompt": str(adapter.system_prompt),
        "answer_postprocess": adapter.answer_postprocess,
        "video_sampling_mode": str(adapter.video_sampling_mode),
        "video_framewise_image_encoding": bool(adapter.video_framewise_image_encoding),
        "row_level_media_budget": bool(adapter.row_level_media_budget),
        "max_context_tokens": adapter.max_context_tokens,
    }
    protocol["identity_sha256"] = _sha256_bytes(_json_payload_bytes(protocol))
    return protocol


def _write_bytes_atomic(output_path: Path, payload: bytes) -> None:
    """Atomically replace one cache artifact with already-validated bytes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        file_descriptor = os.open(temp_path, flags, 0o600)
        with os.fdopen(file_descriptor, "wb") as output_file:
            output_file.write(payload)
            output_file.flush()
            os.fsync(output_file.fileno())
            os.fchmod(output_file.fileno(), 0o644)
        temp_path.replace(output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _read_regular_file_exact(input_path: Path, *, expected_size: int, max_size: int) -> bytes:
    """Read one bounded regular file through a single descriptor to prevent path-swap races."""
    if type(expected_size) is not int or expected_size <= 0 or expected_size > max_size:
        raise ValueError(f"Prepared VLMEval cache file has invalid expected size: {expected_size!r}.")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    file_descriptor = os.open(input_path, flags)
    try:
        file_stat = os.fstat(file_descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"Prepared VLMEval cache artifact is not a regular file: {input_path}")
        if file_stat.st_size != expected_size:
            raise ValueError(f"Prepared VLMEval cache artifact size mismatch: {input_path}")
        with os.fdopen(file_descriptor, "rb", closefd=False) as input_file:
            payload = input_file.read(expected_size + 1)
        final_stat = os.fstat(file_descriptor)
        if final_stat.st_size != expected_size or len(payload) != expected_size:
            raise ValueError(f"Prepared VLMEval cache artifact changed while being read: {input_path}")
        return payload
    finally:
        os.close(file_descriptor)


def _encode_prepared_dataset_state_value(value: object) -> object:
    """Encode one dataset attribute using a strict non-executable JSON value grammar."""
    if isinstance(value, np.generic):
        return _encode_prepared_dataset_state_value(value.item())
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Prepared dataset state contains a non-finite float: {value}")
        return value
    if isinstance(value, list):
        return {
            _VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY: "list",
            "items": [_encode_prepared_dataset_state_value(item) for item in value],
        }
    if isinstance(value, tuple):
        return {
            _VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY: "tuple",
            "items": [_encode_prepared_dataset_state_value(item) for item in value],
        }
    if isinstance(value, dict):
        invalid_keys = [key for key in value if not isinstance(key, str) or key.startswith("__")]
        if invalid_keys:
            raise TypeError(f"Prepared dataset state has unsupported mapping keys: {invalid_keys!r}")
        items: list[list[object]] = []
        for key in sorted(value):
            items.append([key, _encode_prepared_dataset_state_value(value[key])])
        return {
            _VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY: "dict",
            "items": items,
        }
    raise TypeError(f"Prepared dataset state has an unsupported value type: {type(value)!r}")


def _decode_prepared_dataset_state_value(value: object) -> object:
    """Decode one value produced by the strict prepared-dataset state codec."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Prepared dataset state contains a non-finite float: {value}")
        return value
    if not isinstance(value, dict):
        raise TypeError(f"Prepared dataset state contains an invalid encoded value: {type(value)!r}")
    value_type = value.get(_VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY)
    items = value.get("items")
    if set(value) != {_VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY, "items"} or not isinstance(items, list):
        raise ValueError("Prepared dataset state contains a malformed container value.")
    if value_type in {"list", "tuple"}:
        decoded_items = [_decode_prepared_dataset_state_value(item) for item in items]
        return decoded_items if value_type == "list" else tuple(decoded_items)
    if value_type == "dict":
        decoded_mapping: dict[str, object] = {}
        for item in items:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise ValueError("Prepared dataset state contains a malformed mapping item.")
            key = item[0]
            if key.startswith("__") or key in decoded_mapping:
                raise ValueError(f"Prepared dataset state contains an unsafe or duplicate mapping key: {key!r}")
            decoded_mapping[key] = _decode_prepared_dataset_state_value(item[1])
        return decoded_mapping
    raise ValueError(f"Prepared dataset state contains an unknown container type: {value_type!r}")


def _prepared_dataset_state_adapter(dataset_class: type) -> str:
    """Select an explicit trusted-state adapter for one known dataset class."""
    class_identity = _prepared_dataset_class_identity(dataset_class)
    if class_identity not in _VLMEVAL_PREPARED_DATASET_STATE_ATTRIBUTES_BY_CLASS:
        raise TypeError(f"Prepared VLMEval caching has no trusted state schema for {class_identity!r}.")
    if class_identity == "vlmeval.dataset.mvbench.MVBench":
        return _VLMEVAL_PREPARED_DATASET_MVBENCH_STATE_ADAPTER
    return _VLMEVAL_PREPARED_DATASET_PLAIN_STATE_ADAPTER


def _prepared_dataset_state_attributes(dataset_class: type) -> frozenset[str]:
    """Return the audited public instance attributes for one trusted dataset class."""
    class_identity = _prepared_dataset_class_identity(dataset_class)
    try:
        return _VLMEVAL_PREPARED_DATASET_STATE_ATTRIBUTES_BY_CLASS[class_identity]
    except KeyError as exc:
        raise TypeError(f"Prepared VLMEval caching has no trusted state schema for {class_identity!r}.") from exc


def _prepared_dataset_ignored_state_attributes(state_adapter: str) -> set[str]:
    """Return runtime-only attributes reconstructed by one trusted adapter."""
    if state_adapter == _VLMEVAL_PREPARED_DATASET_MVBENCH_STATE_ADAPTER:
        return {"data_list", "decord_method", "transform"}
    if state_adapter == _VLMEVAL_PREPARED_DATASET_PLAIN_STATE_ADAPTER:
        return set()
    raise ValueError(f"Unknown prepared dataset state adapter: {state_adapter!r}")


def _serialize_prepared_dataset_state(dataset: Any, *, state_adapter: str) -> list[list[object]]:
    """Return a strict JSON representation of one trusted dataset instance's state."""
    ignored_attributes = _prepared_dataset_ignored_state_attributes(state_adapter)
    allowed_attributes = _prepared_dataset_state_attributes(type(dataset))
    serialized_attributes = set(vars(dataset)) - {"data"} - ignored_attributes
    unexpected_attributes = sorted(serialized_attributes - allowed_attributes)
    if unexpected_attributes:
        raise ValueError(f"Prepared VLMEval dataset has unaudited public state attributes: {unexpected_attributes!r}.")
    state: list[list[object]] = []
    for name, value in sorted(vars(dataset).items()):
        if name == "data" or name in ignored_attributes:
            continue
        if not name.isidentifier() or name.startswith("_"):
            raise ValueError(f"Prepared dataset state has an unsupported attribute name: {name!r}")
        state.append([name, _encode_prepared_dataset_state_value(value)])
    return state


def _restore_prepared_dataset(
    *,
    expected_class: type,
    state_adapter: str,
    state_payload: object,
    data: Any,
) -> Any:
    """Hydrate a trusted local dataset class without invoking serialized Python behavior."""
    if not isinstance(state_payload, list):
        raise TypeError("Prepared dataset state must be a list of attribute pairs.")
    dataset = object.__new__(expected_class)
    dataset_attributes = object.__getattribute__(dataset, "__dict__")
    if not isinstance(dataset_attributes, dict):
        raise TypeError(f"Prepared VLMEval dataset class has no mutable instance dictionary: {expected_class!r}")
    restored_names: set[str] = set()
    allowed_attributes = _prepared_dataset_state_attributes(expected_class)
    for item in state_payload:
        if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
            raise ValueError("Prepared dataset state contains a malformed attribute pair.")
        name = item[0]
        if (
            not name.isidentifier()
            or name.startswith("_")
            or name == "data"
            or name in restored_names
            or name not in allowed_attributes
        ):
            raise ValueError(f"Prepared dataset state contains an unsafe or duplicate attribute: {name!r}")
        dataset_attributes[name] = _decode_prepared_dataset_state_value(item[1])
        restored_names.add(name)
    dataset_attributes["data"] = data
    if state_adapter == _VLMEVAL_PREPARED_DATASET_MVBENCH_STATE_ADAPTER:
        dataset_module = sys.modules.get(expected_class.__module__)
        if dataset_module is None:
            dataset_module = importlib.import_module(expected_class.__module__)
        transforms_module = getattr(dataset_module, "T", None)
        stack_class = getattr(dataset_module, "Stack", None)
        tensor_transform_class = getattr(dataset_module, "ToTorchFormatTensor", None)
        if (
            transforms_module is None
            or not callable(getattr(transforms_module, "Compose", None))
            or not callable(stack_class)
            or not callable(tensor_transform_class)
        ):
            raise TypeError("Trusted MVBench runtime transform factories are unavailable.")
        dataset_attributes["decord_method"] = {
            "video": object.__getattribute__(dataset, "read_video"),
            "gif": object.__getattribute__(dataset, "read_gif"),
            "frame": object.__getattribute__(dataset, "read_frame"),
        }
        dataset_attributes["transform"] = transforms_module.Compose([stack_class(), tensor_transform_class()])
    elif state_adapter != _VLMEVAL_PREPARED_DATASET_PLAIN_STATE_ADAPTER:
        raise ValueError(f"Unknown prepared dataset state adapter: {state_adapter!r}")
    return dataset


def _prepared_dataset_class_identity(dataset_class: type) -> str:
    """Return the fully qualified identity for one trusted local dataset class."""
    return f"{dataset_class.__module__}.{dataset_class.__qualname__}"


def _resolve_prepared_dataset_class(benchmark: Mapping[str, object]) -> type:
    """Resolve the cache hydration class only from trusted benchmark configuration."""
    _install_vlmeval_optional_dependency_stubs()
    import vlmeval.dataset as vlmeval_dataset

    _install_vlmeval_safe_literal_parsers()
    dataset_class_name = benchmark.get("dataset_class", benchmark.get("class"))
    if not isinstance(dataset_class_name, str) or not dataset_class_name or not dataset_class_name.isidentifier():
        raise ValueError("Prepared VLMEval caching requires an explicit trusted dataset_class name.")
    if not hasattr(vlmeval_dataset, dataset_class_name):
        raise ValueError(f"VLMEval dataset class {dataset_class_name!r} is not available.")
    dataset_class = getattr(vlmeval_dataset, dataset_class_name)
    if not isinstance(dataset_class, type):
        raise TypeError(f"VLMEval dataset class {dataset_class_name!r} is not a class.")
    return dataset_class


def _encode_prepared_dataset_data_value(value: object) -> object:
    """Encode one table cell with exact container and missing-value semantics."""
    import pandas as pd

    type_key = _VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY
    if value is pd.NA:
        return {type_key: "pandas_na"}
    if value is pd.NaT:
        return {type_key: "pandas_nat"}
    if isinstance(value, np.ndarray):
        shape = list(value.shape)
        if value.dtype.hasobject:
            flat_items = value.reshape(-1).tolist()
            return {
                type_key: "numpy_object_array",
                "shape": shape,
                "items": [_encode_prepared_dataset_data_value(item) for item in flat_items],
            }
        return {
            type_key: "numpy_array",
            "dtype": value.dtype.str,
            "shape": shape,
            "base64": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return {
            type_key: "numpy_scalar",
            "dtype": value.dtype.str,
            "base64": base64.b64encode(np.asarray(value).tobytes()).decode("ascii"),
        }
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            float_kind = "nan"
        elif value > 0:
            float_kind = "positive_infinity"
        else:
            float_kind = "negative_infinity"
        return {type_key: "float", "value": float_kind}
    if isinstance(value, bytes):
        return {type_key: "bytes", "base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, list):
        return {type_key: "list", "items": [_encode_prepared_dataset_data_value(item) for item in value]}
    if isinstance(value, tuple):
        return {type_key: "tuple", "items": [_encode_prepared_dataset_data_value(item) for item in value]}
    if isinstance(value, dict):
        invalid_keys = [key for key in value if not isinstance(key, str) or key.startswith("__")]
        if invalid_keys:
            raise TypeError(f"Prepared dataset data has unsupported mapping keys: {invalid_keys!r}")
        return {
            type_key: "dict",
            "items": [[key, _encode_prepared_dataset_data_value(value[key])] for key in sorted(value)],
        }
    raise TypeError(f"Prepared dataset data has an unsupported cell type: {type(value)!r}")


def _decode_prepared_dataset_data_value(value: object) -> object:
    """Decode one cell produced by the strict prepared-dataset table codec."""
    import pandas as pd

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if not isinstance(value, dict):
        raise TypeError(f"Prepared dataset data contains an invalid encoded value: {type(value)!r}")
    type_key = _VLMEVAL_PREPARED_DATASET_STATE_TYPE_KEY
    value_type = value.get(type_key)
    if value_type == "pandas_na" and set(value) == {type_key}:
        return pd.NA
    if value_type == "pandas_nat" and set(value) == {type_key}:
        return pd.NaT
    if value_type == "float" and set(value) == {type_key, "value"}:
        float_values = {"nan": math.nan, "positive_infinity": math.inf, "negative_infinity": -math.inf}
        float_kind = value["value"]
        if not isinstance(float_kind, str) or float_kind not in float_values:
            raise ValueError(f"Prepared dataset data contains an invalid float kind: {float_kind!r}")
        return float_values[float_kind]
    if value_type == "bytes" and set(value) == {type_key, "base64"}:
        encoded_bytes = value["base64"]
        if not isinstance(encoded_bytes, str):
            raise TypeError("Prepared dataset data contains a non-string bytes payload.")
        return base64.b64decode(encoded_bytes, validate=True)
    if value_type in {"list", "tuple"} and set(value) == {type_key, "items"}:
        items = value["items"]
        if not isinstance(items, list):
            raise TypeError("Prepared dataset data contains malformed sequence items.")
        decoded_items = [_decode_prepared_dataset_data_value(item) for item in items]
        return decoded_items if value_type == "list" else tuple(decoded_items)
    if value_type == "dict" and set(value) == {type_key, "items"}:
        items = value["items"]
        if not isinstance(items, list):
            raise TypeError("Prepared dataset data contains malformed mapping items.")
        decoded_mapping: dict[str, object] = {}
        for item in items:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise ValueError("Prepared dataset data contains a malformed mapping item.")
            key = item[0]
            if key.startswith("__") or key in decoded_mapping:
                raise ValueError(f"Prepared dataset data contains an unsafe or duplicate mapping key: {key!r}")
            decoded_mapping[key] = _decode_prepared_dataset_data_value(item[1])
        return decoded_mapping
    if value_type == "numpy_scalar" and set(value) == {type_key, "dtype", "base64"}:
        dtype = value["dtype"]
        encoded_bytes = value["base64"]
        if not isinstance(dtype, str) or not isinstance(encoded_bytes, str):
            raise TypeError("Prepared dataset data contains a malformed NumPy scalar dtype.")
        scalar_bytes = base64.b64decode(encoded_bytes, validate=True)
        scalar_array = np.frombuffer(scalar_bytes, dtype=np.dtype(dtype))
        if scalar_array.size != 1:
            raise ValueError("Prepared dataset data contains malformed NumPy scalar bytes.")
        return scalar_array[0]
    if value_type == "numpy_array" and set(value) == {type_key, "dtype", "shape", "base64"}:
        dtype = value["dtype"]
        shape = value["shape"]
        encoded_bytes = value["base64"]
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(type(size) is int and size >= 0 for size in shape)
            or not isinstance(encoded_bytes, str)
        ):
            raise TypeError("Prepared dataset data contains malformed NumPy array metadata.")
        array_bytes = base64.b64decode(encoded_bytes, validate=True)
        array = np.frombuffer(array_bytes, dtype=np.dtype(dtype))
        if array.size != math.prod(shape):
            raise ValueError("Prepared dataset data NumPy byte count does not match its shape.")
        return array.copy().reshape(shape)
    if value_type == "numpy_object_array" and set(value) == {type_key, "shape", "items"}:
        shape = value["shape"]
        items = value["items"]
        if (
            not isinstance(shape, list)
            or not all(type(size) is int and size >= 0 for size in shape)
            or not isinstance(items, list)
            or len(items) != math.prod(shape)
        ):
            raise TypeError("Prepared dataset data contains malformed NumPy object-array metadata.")
        array = np.empty(len(items), dtype=object)
        for index, item in enumerate(items):
            array[index] = _decode_prepared_dataset_data_value(item)
        return array.reshape(shape)
    raise ValueError(f"Prepared dataset data contains an unknown encoded value type: {value_type!r}")


def _encode_prepared_dataset_data_json(value: object) -> str:
    """Encode one table value as deterministic strict JSON."""
    return json.dumps(
        _encode_prepared_dataset_data_value(value),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _prepared_dataset_data_to_parquet_bytes(data: Any) -> tuple[bytes, str, dict[str, object]]:
    """Serialize prepared rows to behavior-preserving, non-executable Parquet bytes."""
    import pandas as pd

    if isinstance(data, pd.DataFrame):
        if not data.columns.is_unique:
            raise ValueError("Prepared VLMEval cache does not support duplicate DataFrame columns.")
        dataframe = data.copy(deep=True)
        data_kind = "dataframe"
        encoded_object_columns: list[str] = []
        for column, dtype in dataframe.dtypes.items():
            if not pd.api.types.is_object_dtype(dtype):
                continue
            if not isinstance(column, str):
                raise TypeError(f"Prepared VLMEval cache has a non-string object column: {column!r}")
            encoded_object_columns.append(column)
            encoded_values = [_encode_prepared_dataset_data_json(value) for value in dataframe[column].tolist()]
            dataframe[column] = pd.Series(encoded_values, index=dataframe.index, dtype=object)
        data_metadata: dict[str, object] = {
            "encoding": "dataframe_object_columns",
            "object_columns": encoded_object_columns,
        }
    elif isinstance(data, list) and all(isinstance(row, dict) for row in data):
        encoded_rows = [_encode_prepared_dataset_data_json(row) for row in data]
        dataframe = pd.DataFrame({_VLMEVAL_PREPARED_DATASET_ENCODED_ROW_COLUMN: encoded_rows})
        data_kind = "list"
        data_metadata = {"encoding": "encoded_rows"}
    elif isinstance(data, tuple) and all(isinstance(row, dict) for row in data):
        encoded_rows = [_encode_prepared_dataset_data_json(row) for row in data]
        dataframe = pd.DataFrame({_VLMEVAL_PREPARED_DATASET_ENCODED_ROW_COLUMN: encoded_rows})
        data_kind = "tuple"
        data_metadata = {"encoding": "encoded_rows"}
    else:
        raise TypeError(f"Prepared VLMEval cache does not support data type {type(data)!r}.")
    output = io.BytesIO()
    dataframe.to_parquet(output, engine="pyarrow", compression="zstd", index=True)
    payload = output.getvalue()
    if not payload or len(payload) > _VLMEVAL_PREPARED_DATASET_MAX_DATA_BYTES:
        raise ValueError(f"Prepared VLMEval cache payload has invalid size: {len(payload)} bytes.")
    return payload, data_kind, data_metadata


def _prepared_dataset_data_digest(data: Any) -> str:
    """Return a deterministic digest for exact selected rows used by distributed fallback."""
    payload, data_kind, data_metadata = _prepared_dataset_data_to_parquet_bytes(data)
    digest_envelope: dict[str, object] = {
        "data_kind": data_kind,
        "data_metadata": data_metadata,
        "payload_sha256": _sha256_bytes(payload),
    }
    return _sha256_bytes(_json_payload_bytes(digest_envelope))


def _require_prepared_dataset_data(dataset: Any) -> Any:
    """Return prepared dataset rows or raise a consistent error before cache publication."""
    data = getattr(dataset, "data", None)
    if data is None:
        raise ValueError("Prepared VLMEval cache dataset has no data.")
    return data


def _prepared_dataset_data_from_parquet_bytes(
    payload: bytes,
    *,
    data_kind: str,
    data_metadata: Mapping[str, object],
) -> Any:
    """Parse verified Parquet bytes and restore the original table container shape."""
    import pandas as pd

    dataframe = pd.read_parquet(io.BytesIO(payload), engine="pyarrow")
    if data_kind == "dataframe":
        if set(data_metadata) != {"encoding", "object_columns"}:
            raise ValueError("Prepared VLMEval cache has malformed DataFrame encoding metadata.")
        if data_metadata["encoding"] != "dataframe_object_columns":
            raise ValueError(
                f"Prepared VLMEval cache has unsupported DataFrame encoding: {data_metadata['encoding']!r}"
            )
        object_columns = data_metadata["object_columns"]
        if not isinstance(object_columns, list) or not all(isinstance(column, str) for column in object_columns):
            raise TypeError("Prepared VLMEval cache has malformed object-column metadata.")
        for column in object_columns:
            if column not in dataframe.columns:
                raise ValueError(f"Prepared VLMEval cache is missing encoded object column: {column!r}")
            decoded_values = [
                _decode_prepared_dataset_data_value(json.loads(value)) for value in dataframe[column].tolist()
            ]
            dataframe[column] = pd.Series(decoded_values, index=dataframe.index, dtype=object)
        return dataframe
    if set(data_metadata) != {"encoding"} or data_metadata["encoding"] != "encoded_rows":
        raise ValueError("Prepared VLMEval cache has malformed row encoding metadata.")
    if list(dataframe.columns) != [_VLMEVAL_PREPARED_DATASET_ENCODED_ROW_COLUMN]:
        raise ValueError("Prepared VLMEval cache has malformed encoded-row columns.")
    records = [
        _decode_prepared_dataset_data_value(json.loads(value))
        for value in dataframe[_VLMEVAL_PREPARED_DATASET_ENCODED_ROW_COLUMN].tolist()
    ]
    if not all(isinstance(record, dict) for record in records):
        raise TypeError("Prepared VLMEval cache contains a non-mapping encoded row.")
    if data_kind == "list":
        return records
    if data_kind == "tuple":
        return tuple(records)
    raise ValueError(f"Prepared VLMEval cache has unsupported data kind: {data_kind!r}")


def _assert_prepared_dataset_data_equivalent(original: Any, restored: Any) -> None:
    """Fail closed unless safe serialization preserves every observable row value."""
    import pandas as pd

    if isinstance(original, pd.DataFrame) and isinstance(restored, pd.DataFrame):
        if list(original.columns) != list(restored.columns):
            raise ValueError("Prepared VLMEval cache changed DataFrame columns during serialization.")
        if not original.index.equals(restored.index) or list(original.index.names) != list(restored.index.names):
            raise ValueError("Prepared VLMEval cache changed the DataFrame index during serialization.")
        original_dtypes = [str(dtype) for dtype in original.dtypes.tolist()]
        restored_dtypes = [str(dtype) for dtype in restored.dtypes.tolist()]
        if original_dtypes != restored_dtypes:
            raise ValueError(
                f"Prepared VLMEval cache changed DataFrame dtypes: {original_dtypes!r} != {restored_dtypes!r}"
            )
        for row_position in range(len(original)):
            for column_position in range(len(original.columns)):
                original_value = _encode_prepared_dataset_data_json(original.iat[row_position, column_position])
                restored_value = _encode_prepared_dataset_data_json(restored.iat[row_position, column_position])
                if original_value != restored_value:
                    column = original.columns[column_position]
                    raise ValueError(
                        "Prepared VLMEval cache changed a DataFrame cell during serialization: "
                        f"row={row_position}, column={column!r}."
                    )
        return
    if type(original) is type(restored) and isinstance(original, (list, tuple)):
        if _encode_prepared_dataset_data_json(original) != _encode_prepared_dataset_data_json(restored):
            raise ValueError("Prepared VLMEval cache changed encoded rows during serialization.")
        return
    raise TypeError(
        f"Prepared VLMEval cache changed the dataset data container type: {type(original)!r} != {type(restored)!r}."
    )


def _validated_prepared_cache_auth(expected_auth: Mapping[str, object]) -> dict[str, object]:
    """Return a strict current-job cache descriptor received through a trusted channel."""
    required_keys = {"metadata_sha256", "metadata_size", "data_sha256", "data_size"}
    if set(expected_auth) != required_keys:
        raise ValueError("Prepared VLMEval cache authentication descriptor has unexpected fields.")
    auth = dict(expected_auth)
    for digest_key in ("metadata_sha256", "data_sha256"):
        digest = auth[digest_key]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Prepared VLMEval cache authentication has invalid {digest_key}.")
    metadata_size = auth["metadata_size"]
    data_size = auth["data_size"]
    if type(metadata_size) is not int or type(data_size) is not int:
        raise ValueError("Prepared VLMEval cache authentication sizes must be integers.")
    if metadata_size <= 0 or metadata_size > _VLMEVAL_PREPARED_DATASET_MAX_METADATA_BYTES:
        raise ValueError(f"Prepared VLMEval cache metadata size is invalid: {metadata_size}.")
    if data_size <= 0 or data_size > _VLMEVAL_PREPARED_DATASET_MAX_DATA_BYTES:
        raise ValueError(f"Prepared VLMEval cache data size is invalid: {data_size}.")
    auth["metadata_size"] = metadata_size
    auth["data_size"] = data_size
    return auth


def _load_prepared_dataset_cache(
    cache_dir: Path,
    *,
    expected_fingerprint: str,
    expected_class: type,
    expected_auth: Mapping[str, object],
) -> tuple[Any, dict[str, Any]]:
    """Load one same-job-authenticated, non-executable prepared dataset cache entry."""
    auth = _validated_prepared_cache_auth(expected_auth)
    metadata_path = cache_dir / (
        f"{_VLMEVAL_PREPARED_DATASET_METADATA_PREFIX}"
        f"{auth['metadata_sha256']}"
        f"{_VLMEVAL_PREPARED_DATASET_METADATA_SUFFIX}"
    )
    metadata_bytes = _read_regular_file_exact(
        metadata_path,
        expected_size=auth["metadata_size"],
        max_size=_VLMEVAL_PREPARED_DATASET_MAX_METADATA_BYTES,
    )
    if _sha256_bytes(metadata_bytes) != auth["metadata_sha256"]:
        raise ValueError(f"Prepared VLMEval cache metadata digest mismatch: {metadata_path}")
    metadata = json.loads(metadata_bytes)
    if not isinstance(metadata, dict):
        raise ValueError(f"Prepared VLMEval cache metadata is not a mapping: {metadata_path}")
    if int(metadata.get("cache_version", -1)) != _VLMEVAL_PREPARED_DATASET_CACHE_VERSION:
        raise ValueError(f"Prepared VLMEval cache version mismatch: {metadata_path}")
    if str(metadata.get("fingerprint", "")) != expected_fingerprint:
        raise ValueError(f"Prepared VLMEval cache fingerprint mismatch: {metadata_path}")
    if str(metadata.get("dataset_class", "")) != _prepared_dataset_class_identity(expected_class):
        raise ValueError(f"Prepared VLMEval cache dataset-class mismatch: {metadata_path}")
    expected_state_adapter = _prepared_dataset_state_adapter(expected_class)
    if metadata.get("state_adapter") != expected_state_adapter:
        raise ValueError(f"Prepared VLMEval cache state-adapter mismatch: {metadata_path}")

    data_sha256 = str(auth["data_sha256"])
    expected_data_filename = (
        f"{_VLMEVAL_PREPARED_DATASET_DATA_PREFIX}{data_sha256}{_VLMEVAL_PREPARED_DATASET_DATA_SUFFIX}"
    )
    if str(metadata.get("data_filename", "")) != expected_data_filename:
        raise ValueError(f"Prepared VLMEval cache data filename mismatch: {metadata_path}")
    if str(metadata.get("data_sha256", "")) != data_sha256 or int(metadata.get("data_size", -1)) != auth["data_size"]:
        raise ValueError(f"Prepared VLMEval cache data identity mismatch: {metadata_path}")
    data_path = cache_dir / expected_data_filename
    data_bytes = _read_regular_file_exact(
        data_path,
        expected_size=auth["data_size"],
        max_size=_VLMEVAL_PREPARED_DATASET_MAX_DATA_BYTES,
    )
    if _sha256_bytes(data_bytes) != data_sha256:
        raise ValueError(f"Prepared VLMEval cache data digest mismatch: {data_path}")

    data_kind = str(metadata.get("data_kind", ""))
    data_metadata = metadata.get("data_metadata")
    if not isinstance(data_metadata, dict):
        raise ValueError(f"Prepared VLMEval cache has no data encoding metadata: {metadata_path}")
    data = _prepared_dataset_data_from_parquet_bytes(
        data_bytes,
        data_kind=data_kind,
        data_metadata=data_metadata,
    )
    expected_num_rows = int(metadata.get("selected_num_rows", -1))
    if expected_num_rows < 0 or _data_length(data) != expected_num_rows:
        raise ValueError(f"Prepared VLMEval cache row-count mismatch: {data_path}")
    dataset = _restore_prepared_dataset(
        expected_class=expected_class,
        state_adapter=expected_state_adapter,
        state_payload=metadata.get("dataset_state"),
        data=data,
    )
    expected_dataset_name = str(metadata.get("dataset_name", ""))
    actual_dataset_name = str(getattr(dataset, "dataset_name", ""))
    if not expected_dataset_name or actual_dataset_name != expected_dataset_name:
        raise ValueError(f"Prepared VLMEval cache dataset-name mismatch: {metadata_path}")
    if not isinstance(metadata.get("subset_manifest"), dict):
        raise ValueError(f"Prepared VLMEval cache has no subset manifest: {metadata_path}")
    return dataset, metadata


def _write_prepared_dataset_cache(
    cache_dir: Path,
    *,
    dataset: Any,
    fingerprint: str,
    subset_manifest: dict[str, Any],
) -> dict[str, object]:
    """Publish one non-executable prepared dataset and return its in-process trust descriptor."""
    data = _require_prepared_dataset_data(dataset)
    state_adapter = _prepared_dataset_state_adapter(type(dataset))
    dataset_state = _serialize_prepared_dataset_state(dataset, state_adapter=state_adapter)
    data_bytes, data_kind, data_metadata = _prepared_dataset_data_to_parquet_bytes(data)
    restored_data = _prepared_dataset_data_from_parquet_bytes(
        data_bytes,
        data_kind=data_kind,
        data_metadata=data_metadata,
    )
    _assert_prepared_dataset_data_equivalent(data, restored_data)
    data_sha256 = _sha256_bytes(data_bytes)
    data_filename = f"{_VLMEVAL_PREPARED_DATASET_DATA_PREFIX}{data_sha256}{_VLMEVAL_PREPARED_DATASET_DATA_SUFFIX}"
    data_path = cache_dir / data_filename
    _write_bytes_atomic(data_path, data_bytes)

    metadata: dict[str, object] = {
        "cache_version": _VLMEVAL_PREPARED_DATASET_CACHE_VERSION,
        "fingerprint": fingerprint,
        "dataset_name": str(getattr(dataset, "dataset_name", subset_manifest.get("dataset_name", ""))),
        "dataset_class": _prepared_dataset_class_identity(type(dataset)),
        "state_adapter": state_adapter,
        "dataset_state": dataset_state,
        "data_filename": data_filename,
        "data_kind": data_kind,
        "data_metadata": data_metadata,
        "data_sha256": data_sha256,
        "data_size": len(data_bytes),
        "selected_num_rows": _data_length(data),
        "subset_manifest": subset_manifest,
    }
    metadata_bytes = _json_payload_bytes(metadata)
    if len(metadata_bytes) > _VLMEVAL_PREPARED_DATASET_MAX_METADATA_BYTES:
        raise ValueError(f"Prepared VLMEval cache metadata is too large: {len(metadata_bytes)} bytes.")
    metadata_sha256 = _sha256_bytes(metadata_bytes)
    metadata_path = cache_dir / (
        f"{_VLMEVAL_PREPARED_DATASET_METADATA_PREFIX}{metadata_sha256}{_VLMEVAL_PREPARED_DATASET_METADATA_SUFFIX}"
    )
    _write_bytes_atomic(metadata_path, metadata_bytes)
    return {
        "metadata_sha256": metadata_sha256,
        "metadata_size": len(metadata_bytes),
        "data_sha256": data_sha256,
        "data_size": len(data_bytes),
    }


def _load_or_build_prepared_dataset(
    *,
    benchmark: dict[str, Any],
    build_benchmark: dict[str, Any],
    output_root: Path,
    cache_root: str | Path | None,
    manifest_path: Path,
) -> tuple[Any, str | None, str, bool, float, dict[str, object] | None, list[int], str | None]:
    """Load a same-job-trusted prepared subset or build and safely cache it on rank 0."""
    cache_dir, fingerprint = _prepared_dataset_cache_dir(
        benchmark=benchmark,
        output_root=output_root,
        cache_root=cache_root,
    )
    cache_key = _prepared_dataset_cache_key(cache_dir)
    trusted_auth = _VLMEVAL_TRUSTED_PREPARED_CACHE_AUTHS.get(cache_key)
    cache_load_start = time.perf_counter()
    if trusted_auth is not None:
        try:
            dataset_class = _resolve_prepared_dataset_class(benchmark)
            dataset, metadata = _load_prepared_dataset_cache(
                cache_dir,
                expected_fingerprint=fingerprint,
                expected_class=dataset_class,
                expected_auth=trusted_auth,
            )
        except Exception as exc:
            _VLMEVAL_TRUSTED_PREPARED_CACHE_AUTHS.pop(cache_key, None)
            logging.warning("Ignoring invalid prepared VLMEval cache entry %s: %s", cache_dir, exc)
        else:
            _canonicalize_vlmeval_eval_fields(dataset, benchmark)
            subset_manifest = metadata["subset_manifest"]
            assert isinstance(subset_manifest, dict)
            _write_json_atomic(manifest_path, subset_manifest)
            cache_load_seconds = time.perf_counter() - cache_load_start
            logging.info("VLMEval prepared dataset cache hit for %s: %s", benchmark["name"], cache_dir)
            positions = _validated_subset_positions(subset_manifest.get("positions"), source="authenticated metadata")
            return (
                dataset,
                str(cache_dir),
                fingerprint,
                True,
                cache_load_seconds,
                dict(trusted_auth),
                positions,
                str(trusted_auth["data_sha256"]),
            )

    dataset = build_vlmeval_dataset(build_benchmark)
    _canonicalize_vlmeval_eval_fields(dataset, benchmark)
    subset_manifest = _apply_dataset_subset(dataset, benchmark, manifest_path=manifest_path)
    if subset_manifest is None:
        data = getattr(dataset, "data", None)
        if data is None:
            raise ValueError(f"VLMEval dataset {benchmark['name']!r} has no data to cache.")
        positions = list(range(_data_length(data)))
        subset_manifest = _write_subset_manifest(
            manifest_path=manifest_path,
            dataset=dataset,
            benchmark=benchmark,
            original_data=data,
            positions=positions,
            selection_strategy="full",
            sample_seed=None,
            source_manifest_path=_resolve_subset_manifest_replay_path(benchmark),
        )

    prepared_cache_dir: str | None = str(cache_dir)
    prepared_cache_auth: dict[str, object] | None = None
    try:
        dataset_class = _resolve_prepared_dataset_class(benchmark)
        if type(dataset) is not dataset_class:
            raise TypeError(
                f"Prepared VLMEval dataset class mismatch: built={type(dataset)!r}, expected={dataset_class!r}."
            )
        prepared_cache_auth = _write_prepared_dataset_cache(
            cache_dir,
            dataset=dataset,
            fingerprint=fingerprint,
            subset_manifest=subset_manifest,
        )
    except Exception as exc:
        prepared_cache_dir = None
        logging.warning("Unable to write prepared VLMEval cache entry %s: %s", cache_dir, exc)
    else:
        _VLMEVAL_TRUSTED_PREPARED_CACHE_AUTHS[cache_key] = dict(prepared_cache_auth)
        logging.info("VLMEval prepared dataset cache miss for %s; wrote %s", benchmark["name"], cache_dir)
    positions = _validated_subset_positions(subset_manifest.get("positions"), source="rank-0 materialization")
    data_digest: str | None = None
    if prepared_cache_auth is not None:
        data_digest = str(prepared_cache_auth["data_sha256"])
    else:
        try:
            data_digest = _prepared_dataset_data_digest(_require_prepared_dataset_data(dataset))
        except Exception as exc:
            logging.warning("Unable to authenticate distributed VLMEval fallback rows: %s", exc)
    return dataset, prepared_cache_dir, fingerprint, False, 0.0, prepared_cache_auth, positions, data_digest


def _parse_judge_args(judge_args: str | dict[str, Any] | None) -> dict[str, Any]:
    """Parse optional judge kwargs supplied through config."""
    if judge_args is None:
        return {}
    if isinstance(judge_args, dict):
        return dict(judge_args)
    return dict(json.loads(judge_args))


def _build_evaluate_kwargs(
    benchmark: dict[str, Any],
    *,
    judge: str | None,
    judge_args: str | dict[str, Any] | None,
    judge_nproc: int,
) -> dict[str, Any]:
    """Build VLMEvalKit evaluator kwargs from benchmark and callback config."""
    evaluate_kwargs = dict(benchmark.get("evaluate_kwargs", {}))
    evaluate_kwargs.update(_parse_judge_args(judge_args))
    if judge is not None:
        evaluate_kwargs.setdefault("model", judge)
    if judge_nproc > 0:
        evaluate_kwargs.setdefault("nproc", int(judge_nproc))
    return evaluate_kwargs


def _benchmark_requires_configured_judge(benchmark: dict[str, Any]) -> bool:
    """Return whether this benchmark requires an explicit judge model for scoring."""
    return bool(benchmark.get("requires_judge", False))


def _benchmark_requires_nltk_wordnet(benchmark: dict[str, Any]) -> bool:
    """Return whether benchmark scoring needs the NLTK WordNet corpus."""
    benchmark_markers = {
        str(benchmark.get("name", "")),
        str(benchmark.get("dataset_name", "")),
        str(benchmark.get("dataset_class", "")),
    }
    return any(marker.lower().replace("-", "_") == "ocrbench_v2" for marker in benchmark_markers)


def _nltk_data_resource_is_available(nltk_module: ModuleType, resource_path: str) -> bool:
    """Return whether an NLTK data resource is importable as a directory or zip corpus."""
    resource_candidates = [resource_path]
    if not resource_path.endswith(".zip"):
        resource_candidates.append(f"{resource_path}.zip")

    for candidate_path in resource_candidates:
        try:
            nltk_module.data.find(candidate_path)
            return True
        except LookupError:
            continue
    return False


def _ensure_nltk_data_resource(resource_path: str, download_name: str) -> None:
    """Download one NLTK data resource into the configured runtime cache if missing."""
    try:
        import nltk
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"VLMEval benchmark scoring requires NLTK data resource {download_name!r}, but nltk is not installed."
        ) from exc

    nltk_data_dir = os.environ.get("NLTK_DATA")
    if nltk_data_dir:
        Path(nltk_data_dir).mkdir(parents=True, exist_ok=True)
        if nltk_data_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_data_dir)

    if _nltk_data_resource_is_available(nltk, resource_path):
        return

    download_ok = nltk.download(download_name, download_dir=nltk_data_dir, quiet=True)
    if not download_ok:
        raise RuntimeError(f"Failed to download NLTK data resource {download_name!r} into {nltk_data_dir!r}.")

    if not _nltk_data_resource_is_available(nltk, resource_path):
        raise RuntimeError(
            f"Downloaded NLTK data resource {download_name!r}, but {resource_path!r} is still not importable."
        )


def _prepare_benchmark_runtime_requirements(benchmark: dict[str, Any]) -> None:
    """Prepare optional scorer resources for one VLMEval benchmark."""
    if _benchmark_requires_nltk_wordnet(benchmark):
        _ensure_nltk_data_resource("corpora/wordnet", "wordnet")


def _has_configured_judge_model(evaluate_kwargs: dict[str, Any]) -> bool:
    """Return whether evaluator kwargs contain an explicit non-empty judge model."""
    return bool(str(evaluate_kwargs.get("model", "")).strip())


def _evaluate_dataset(
    evaluate_callable: Callable[..., object],
    result_file: str,
    benchmark: dict[str, Any],
    *,
    judge: str | None,
    judge_args: str | dict[str, Any] | None,
    judge_nproc: int,
) -> Any:
    """Call the dataset's native VLMEvalKit evaluator with compatible kwargs."""
    evaluate_kwargs = _build_evaluate_kwargs(
        benchmark,
        judge=judge,
        judge_args=judge_args,
        judge_nproc=judge_nproc,
    )

    filtered_kwargs = _filter_kwargs_for_callable(evaluate_callable, evaluate_kwargs)
    return evaluate_callable(result_file, **filtered_kwargs)


def _is_scalar_number(value: object) -> bool:
    """Return whether a value is a non-boolean scalar number."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _is_numeric(value: object) -> bool:
    """Return whether a value is a finite scalar number suitable for W&B."""
    return _is_scalar_number(value) and math.isfinite(float(value))


def _parse_numeric_metric_string(value: object, metric_name: str) -> float | None:
    """Parse a strict finite decimal metric string, ignoring non-numeric scorer labels."""
    if not isinstance(value, str):
        return None
    stripped_value = value.strip()
    if _VLMEVAL_NUMERIC_METRIC_STRING_PATTERN.fullmatch(stripped_value) is None:
        return None
    numeric_value = float(stripped_value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"VLMEval scorer returned a non-finite metric {metric_name}={value!r}.")
    return numeric_value


def _flatten_numeric_scores(score: Any, prefix: str = "") -> dict[str, float]:
    """Flatten numeric fields from VLMEvalKit score objects."""
    flattened: dict[str, float] = {}
    if _is_scalar_number(score):
        numeric_score = float(score)
        if not math.isfinite(numeric_score):
            raise ValueError(f"VLMEval scorer returned a non-finite metric {prefix or 'score'}={numeric_score!r}.")
        flattened[prefix or "score"] = numeric_score
        return flattened

    numeric_string_score = _parse_numeric_metric_string(score, prefix or "score")
    if numeric_string_score is not None:
        flattened[prefix or "score"] = numeric_string_score
        return flattened

    if hasattr(score, "to_dict") and hasattr(score, "columns"):
        records = score.to_dict(orient="records")
        if len(records) == 1:
            return _flatten_numeric_scores(records[0], prefix=prefix)
        for column in getattr(score, "columns", []):
            raw_values = score[column].tolist()
            nonfinite_values = [value for value in raw_values if _is_scalar_number(value) and not _is_numeric(value)]
            if nonfinite_values:
                raise ValueError(f"VLMEval scorer returned non-finite values in column {column!r}.")
            metric_name = f"{prefix}/{column}" if prefix else str(column)
            values: list[float] = []
            for value in raw_values:
                if _is_numeric(value):
                    values.append(float(value))
                    continue
                parsed_value = _parse_numeric_metric_string(value, metric_name)
                if parsed_value is not None:
                    values.append(parsed_value)
            if values:
                metric_value = math.fsum(values) / len(values)
                if not math.isfinite(metric_value):
                    raise ValueError(f"VLMEval scorer aggregate {metric_name!r} is non-finite.")
                flattened[metric_name] = metric_value
        return flattened

    if isinstance(score, dict):
        for key, value in score.items():
            metric_name = f"{prefix}/{key}" if prefix else str(key)
            flattened.update(_flatten_numeric_scores(value, prefix=metric_name))
    return flattened


def _select_overall_score(flattened_scores: dict[str, float]) -> float | None:
    """Select a stable overall metric from a flattened VLMEval score dict."""
    preferred_suffixes = ("overall", "overall_score", "accuracy", "acc", "score", "mean")
    lower_to_key = {key.lower(): key for key in flattened_scores}
    for suffix in preferred_suffixes:
        if suffix in lower_to_key:
            return flattened_scores[lower_to_key[suffix]]
    for key in sorted(flattened_scores):
        lower_key = key.lower()
        if any(lower_key.endswith(f"/{suffix}") or lower_key.endswith(f"_{suffix}") for suffix in preferred_suffixes):
            return flattened_scores[key]
    if len(flattened_scores) == 1:
        return next(iter(flattened_scores.values()))
    return None


def _validate_vlmeval_scores(
    flattened_scores: dict[str, float],
    overall_score: float | None,
    *,
    require_overall_score: bool,
    overall_score_range: tuple[float, float] | None,
) -> float | None:
    """Validate scorer output against the benchmark's explicit primary-score contract."""
    if not flattened_scores:
        raise ValueError("VLMEval scorer returned no finite numeric metrics.")
    invalid_scores = {
        key: value
        for key, value in flattened_scores.items()
        if not isinstance(value, float | int) or not math.isfinite(float(value))
    }
    if invalid_scores:
        raise ValueError(f"VLMEval scorer returned non-finite metrics: {invalid_scores}.")
    if overall_score is None:
        if require_overall_score:
            raise ValueError("VLMEval scorer returned no required overall score.")
        return None
    if not math.isfinite(float(overall_score)):
        raise ValueError(f"VLMEval scorer returned a non-finite overall score: {overall_score!r}.")
    normalized_overall_score = float(overall_score)
    if overall_score_range is not None:
        minimum_score, maximum_score = overall_score_range
        if not math.isfinite(minimum_score) or not math.isfinite(maximum_score) or minimum_score > maximum_score:
            raise ValueError(f"VLMEval benchmark has an invalid overall-score range: {overall_score_range!r}.")
    if overall_score_range is not None and not (
        overall_score_range[0] <= normalized_overall_score <= overall_score_range[1]
    ):
        raise ValueError(
            "VLMEval scorer returned an overall score outside its benchmark contract "
            f"{overall_score_range!r}: {overall_score!r}."
        )
    return normalized_overall_score


def _resolve_vlmeval_score_contract(benchmark: dict[str, Any]) -> tuple[bool, tuple[float, float] | None]:
    """Return the benchmark's explicit primary-score requirement and finite range."""
    require_overall_score = benchmark.get("require_overall_score", False)
    if not isinstance(require_overall_score, bool):
        raise ValueError("VLMEval benchmark require_overall_score must be a boolean.")

    raw_range = benchmark.get("overall_score_range")
    if raw_range is None:
        return require_overall_score, None
    if not isinstance(raw_range, list | tuple) or len(raw_range) != 2:
        raise ValueError("VLMEval benchmark overall_score_range must contain exactly two numeric bounds.")
    if any(isinstance(bound, bool) or not isinstance(bound, int | float) for bound in raw_range):
        raise ValueError("VLMEval benchmark overall_score_range bounds must be numeric.")
    return require_overall_score, (float(raw_range[0]), float(raw_range[1]))


def _score_to_metric_dict(score: Any) -> dict[str, Any] | None:
    """Convert common VLMEvalKit score objects to the metric-fork parser input."""
    if isinstance(score, dict):
        return dict(score)

    if hasattr(score, "to_dict") and hasattr(score, "columns"):
        columns = [str(column) for column in getattr(score, "columns", [])]
        index_values = [str(index_value) for index_value in getattr(score, "index", [])]
        data_rows = [[_json_safe_manifest_value(value) for value in row] for row in score.to_numpy().tolist()]
        if len(columns) == 1:
            data_values = [row[0] if row else None for row in data_rows]
        else:
            data_values = data_rows
        score_dict: dict[str, Any] = dict(zip(index_values, data_values, strict=False))
        if columns:
            score_dict["__columns__"] = columns
        return score_dict

    return None


def _resolve_vlmeval_metric_score_parser(
    *,
    vlmeval_metric_root: str | None,
    vlmevalkit_path: str | None,
) -> Callable[..., object] | None:
    """Resolve the exact optional score-parser callable before provenance capture."""
    try:
        from vlmeval_metric.score_parser import extract_overall_score
    except ModuleNotFoundError:
        add_vlmeval_metric_path(vlmeval_metric_root=vlmeval_metric_root, vlmevalkit_path=vlmevalkit_path)
        try:
            from vlmeval_metric.score_parser import extract_overall_score
        except ModuleNotFoundError:
            return None
    if not callable(extract_overall_score):
        raise TypeError("vlmeval_metric.score_parser.extract_overall_score is not callable.")
    return extract_overall_score


def _select_vlmeval_metric_overall_score(
    score: Any,
    *,
    dataset_name: str,
    score_parser: Callable[..., object] | None,
) -> float | None:
    """Use the internal score parser while preserving native percentage scales."""
    if dataset_name in _VLMEVAL_NATIVE_PERCENT_DATASETS:
        # DocVQA and InfoVQA return a 0-100 percentage directly. Values below
        # one are still percentages, not fractions, so the generic parser's
        # <=1 rescaling heuristic would inflate a legitimate 0.78125% to 78.125%.
        return _select_overall_score(_flatten_numeric_scores(score))

    score_dict = _score_to_metric_dict(score)
    if score_dict is None:
        return None

    if score_parser is None:
        return None

    try:
        parsed_score = score_parser(score_dict, dataset_name=dataset_name)
    except Exception:
        return None
    if not _is_numeric(parsed_score):
        return None
    return float(parsed_score)


def _result_file_from_work_dir(work_dir: Path, model_name: str, dataset_name: str) -> str:
    """Return the VLMEvalKit prediction file path for a dataset."""
    from vlmeval.smp import get_pred_file_path

    result_file = get_pred_file_path(str(work_dir), model_name, dataset_name, use_env_format=True)
    if Path(result_file).exists():
        return result_file

    fallback_matches = sorted(work_dir.glob(f"{model_name}_{dataset_name}.*"))
    if fallback_matches:
        return str(fallback_matches[0])
    return result_file


def _result_file_name_from_work_dir(work_dir: Path, model_name: str, dataset_name: str) -> str:
    """Return the VLMEvalKit prediction filename for a dataset."""
    from vlmeval.smp import get_pred_file_path

    return Path(get_pred_file_path(str(work_dir), model_name, dataset_name, use_env_format=True)).name


def _resolve_benchmark_max_new_tokens(benchmark: dict[str, Any], default_max_new_tokens: int) -> int:
    """Return the generation length cap for one benchmark."""
    max_tokens = benchmark.get(
        "max_new_tokens",
        benchmark.get("generation_max_new_tokens", benchmark.get("max_tokens", default_max_new_tokens)),
    )
    return max(1, int(max_tokens))


def _resolve_benchmark_temperature(benchmark: dict[str, Any], default_temperature: float) -> float:
    """Return the generation temperature for one benchmark."""
    resolved_temperature = benchmark.get("generation_temperature", benchmark.get("temperature", default_temperature))
    return float(resolved_temperature)


def _resolve_benchmark_do_sample(
    benchmark: dict[str, Any],
    default_do_sample: bool,
    *,
    resolved_temperature: float,
) -> bool:
    """Return whether one benchmark should sample during generation."""
    do_sample = benchmark.get("generation_do_sample", benchmark.get("do_sample"))
    if do_sample is not None:
        return bool(do_sample)
    if resolved_temperature > 0:
        return True
    return bool(default_do_sample)


def _resolve_benchmark_video_default_kwargs(benchmark: dict[str, Any]) -> dict[str, Any]:
    """Return benchmark-local model-side video defaults."""
    video_default_kwargs = benchmark.get("model_video_kwargs", benchmark.get("video_kwargs", {}))
    if isinstance(video_default_kwargs, Mapping):
        return dict(video_default_kwargs)
    return {}


def _ensure_vlmeval_runtime_dirs(output_root: Path, cache_root: str | Path | None = None) -> None:
    """Redirect VLMEvalKit cache/data roots when the process env has no writable location."""
    resolved_cache_root = Path(cache_root).expanduser() if cache_root is not None else output_root
    runtime_dirs = {
        "LMUData": resolved_cache_root / "LMUData",
        "MPLCONFIGDIR": resolved_cache_root / "matplotlib",
        "XDG_CACHE_HOME": resolved_cache_root / "xdg",
        "HF_HOME": resolved_cache_root / "huggingface",
        "NLTK_DATA": resolved_cache_root / "nltk_data",
    }
    for env_key, runtime_dir in runtime_dirs.items():
        if os.environ.get(env_key):
            continue
        runtime_dir.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(runtime_dir)


@_preserve_multiprocessing_start_method
def run_vlmeval_online_probe(
    model: Any,
    *,
    benchmarks: list[str | dict[str, Any]],
    iteration: int,
    work_dir: str | None = None,
    vlmevalkit_path: str | None = None,
    model_name: str = VLMEVAL_ONLINE_DEFAULT_MODEL_NAME,
    metric_prefix: str = VLMEVAL_ONLINE_DEFAULT_METRIC_PREFIX,
    patch_size: tuple[int, int, int] = (1, 16, 16),
    min_resolution: tuple[int, int] = (384, 384),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = 384 * 384,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    downsample_strategy: str = "single_pass",
    max_new_tokens: int = 2048,
    do_sample: bool = False,
    temperature: float = 0.0,
    answer_postprocess: str | None = VLMEVAL_ONLINE_DEFAULT_ANSWER_POSTPROCESS,
    thinking_mode: str = VLMEVAL_ONLINE_DEFAULT_THINKING_MODE,
    system_prompt: str = "You are a helpful assistant.",
    video_max_frames: int | None = 64,
    video_max_pixels: int | None = None,
    video_sampling_mode: str = VLMEVAL_ONLINE_VIDEO_SAMPLING_FRAME_INDICES,
    plain_video_target_fps: float = 4.0,
    plain_video_max_video_token_length: int = 12_288,
    plain_video_min_fps_thres: int = 2,
    plain_video_processor_min_height_width: int = 64,
    plain_video_processor_patch_size: int = 16,
    plain_video_processor_temporal_patch_size: int = 1,
    plain_video_processor_merge_size: int = 2,
    video_framewise_image_encoding: bool = False,
    row_level_media_budget: bool = False,
    max_context_tokens: int | None = None,
    verbose: bool = False,
    api_nproc: int = 1,
    judge: str | None = None,
    judge_args: str | dict[str, Any] | None = None,
    judge_nproc: int = 1,
    vlmeval_metric_root: str | None = None,
    cache_root: str | None = None,
    use_vlmeval_metric_score_parser: bool = True,
) -> dict[str, float]:
    """Run configured VLMEvalKit image/video VQA benchmarks against the tokenizer model."""
    if not benchmarks:
        return {}

    rank, world_size = _resolve_vlmeval_rank_world()
    output_root = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "tokenizer_vlmeval_online"
    invocation_id = _create_vlmeval_invocation_id(iteration=iteration, rank=rank)
    iteration_root = output_root / f"iter_{int(iteration):09d}" / f"attempt_{invocation_id}"
    aggregated: dict[str, float] = {}
    benchmark_artifacts: dict[str, dict[str, object]] = {}
    infer_data_job: Any | None = None
    infer_data_job_video: Any | None = None
    adapter: UniAEVLMEvalAdapter | None = None
    score_parser_callable: Callable[..., object] | None = None
    code_identity: dict[str, object] | None = None
    setup_error: str | None = None
    setup_start = time.perf_counter()
    try:
        _ensure_vlmeval_runtime_dirs(output_root, cache_root=cache_root)
        infer_data_job = _import_vlmeval_infer_data_job(vlmevalkit_path)
        infer_data_job_video = _import_vlmeval_video_infer_data_job(vlmevalkit_path)
        if use_vlmeval_metric_score_parser:
            score_parser_callable = _resolve_vlmeval_metric_score_parser(
                vlmeval_metric_root=vlmeval_metric_root,
                vlmevalkit_path=vlmevalkit_path,
            )
        code_identity = _vlmeval_code_identity(
            infer_data_job=infer_data_job,
            infer_data_job_video=infer_data_job_video,
            score_parser=score_parser_callable,
            vlmeval_metric_root=vlmeval_metric_root,
            vlmevalkit_path=vlmevalkit_path,
        )
        iteration_root.mkdir(parents=True, exist_ok=True)
        adapter = UniAEVLMEvalAdapter(
            model,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            padding_type=padding_type,
            downsample_strategy=downsample_strategy,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            answer_postprocess=answer_postprocess,
            thinking_mode=thinking_mode,
            system_prompt=system_prompt,
            video_max_frames=video_max_frames,
            video_max_pixels=video_max_pixels,
            video_sampling_mode=video_sampling_mode,
            plain_video_target_fps=plain_video_target_fps,
            plain_video_max_video_token_length=plain_video_max_video_token_length,
            plain_video_min_fps_thres=plain_video_min_fps_thres,
            plain_video_processor_min_height_width=plain_video_processor_min_height_width,
            plain_video_processor_patch_size=plain_video_processor_patch_size,
            plain_video_processor_temporal_patch_size=plain_video_processor_temporal_patch_size,
            plain_video_processor_merge_size=plain_video_processor_merge_size,
            video_framewise_image_encoding=video_framewise_image_encoding,
            row_level_media_budget=row_level_media_budget,
            max_context_tokens=max_context_tokens,
        )
    except Exception as exc:
        setup_error = f"{type(exc).__name__}: {exc}"
        logging.exception("VLMEval online setup failed on rank %s.", rank)
    setup_payloads = _gather_vlmeval_rank_payloads(
        {
            "rank": rank,
            "phase": "setup",
            "ok": setup_error is None,
            "error": setup_error,
            "setup_seconds": time.perf_counter() - setup_start,
            "code_identity_sha256": code_identity.get("identity_sha256") if code_identity is not None else None,
        },
        world_size=world_size,
    )
    code_identity_digests = [payload.get("code_identity_sha256") for payload in setup_payloads]
    code_identity_digests_valid = all(
        isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
        for digest in code_identity_digests
    )
    code_identity_mismatch = not code_identity_digests_valid or any(
        digest != code_identity_digests[0] for digest in code_identity_digests[1:]
    )
    if _rank_payloads_have_failure(setup_payloads) or code_identity_mismatch:
        if rank == 0:
            setup_failure_summary = _rank_payload_failure_summary(setup_payloads)
            if code_identity_mismatch:
                setup_failure_summary = (
                    f"{setup_failure_summary}; " if setup_failure_summary else ""
                ) + f"ranks resolved different VLMEval code identities: {code_identity_digests}"
            logging.warning(
                "VLMEval online setup failed before benchmark collectives: %s",
                setup_failure_summary,
            )
            aggregated[f"{metric_prefix}/setup_failed"] = 1.0
            aggregated[f"{metric_prefix}/setup_seconds_max"] = _rank_payload_numeric_max(
                setup_payloads,
                "setup_seconds",
            )
            for raw_benchmark in benchmarks:
                try:
                    benchmark = _normalize_benchmark(raw_benchmark)
                except Exception:
                    continue
                benchmark_name = _sanitize_metric_part(benchmark["name"])
                benchmark_prefix = f"{metric_prefix}/{benchmark_name}"
                aggregated[f"{benchmark_prefix}/failed"] = 1.0
                aggregated[f"{benchmark_prefix}/setup_failed"] = 1.0
        return aggregated

    assert infer_data_job is not None
    assert adapter is not None
    assert code_identity is not None
    for raw_benchmark in benchmarks:
        benchmark = _normalize_benchmark(raw_benchmark)
        benchmark_name = _sanitize_metric_part(benchmark["name"])
        benchmark_prefix = f"{metric_prefix}/{benchmark_name}"
        benchmark_dir = iteration_root / benchmark_name

        dataset: Any | None = None
        dataset_evaluate_callable: Callable[..., object] | None = None
        benchmark_code_identity: dict[str, object] | None = None
        dataset_name = str(benchmark["dataset_name"])
        full_data: Any | None = None
        full_sample_count = 0
        shard_sample_count = 0
        build_benchmark = dict(benchmark)
        build_benchmark["_skip_subset_limit"] = True
        prepare_error: str | None = None
        prepare_start = time.perf_counter()
        prepared_cache_dir: str | None = None
        prepared_cache_fingerprint = _prepared_dataset_cache_fingerprint(benchmark)
        prepared_cache_auth: dict[str, object] | None = None
        prepared_subset_positions: list[int] | None = None
        prepared_data_sha256: str | None = None
        prepared_cache_was_warm = False
        prepared_cache_publish_failed = False
        prepared_cache_load_seconds = 0.0
        prepared_cache_load_error: str | None = None
        prepared_cache_fallback = False
        staged_image_rows = 0
        repaired_image_files = 0
        staged_video_files = 0
        repaired_video_files = 0
        repaired_video_frame_files = 0
        if rank == 0:
            try:
                _prepare_benchmark_runtime_requirements(benchmark)
                benchmark_dir.mkdir(parents=True, exist_ok=True)
                (
                    dataset,
                    prepared_cache_dir,
                    prepared_cache_fingerprint,
                    prepared_cache_was_warm,
                    prepared_cache_load_seconds,
                    prepared_cache_auth,
                    prepared_subset_positions,
                    prepared_data_sha256,
                ) = _load_or_build_prepared_dataset(
                    benchmark=benchmark,
                    build_benchmark=build_benchmark,
                    output_root=output_root,
                    cache_root=cache_root,
                    manifest_path=benchmark_dir / "subset_manifest.json",
                )
            except Exception as exc:
                prepare_error = f"{type(exc).__name__}: {exc}"
                logging.exception(
                    "VLMEval online benchmark %s rank-0 materialization failed.",
                    benchmark["name"],
                )
        materialize_payloads = _gather_vlmeval_rank_payloads(
            {
                "rank": rank,
                "phase": "materialize",
                "ok": prepare_error is None,
                "error": prepare_error,
                "prepare_seconds": time.perf_counter() - prepare_start,
                "prepared_cache_dir": prepared_cache_dir,
                "prepared_cache_fingerprint": prepared_cache_fingerprint,
                "prepared_cache_auth": prepared_cache_auth,
                "prepared_subset_positions": prepared_subset_positions,
                "prepared_data_sha256": prepared_data_sha256,
                "prepared_cache_hit": prepared_cache_was_warm,
                "prepared_cache_load_seconds": prepared_cache_load_seconds,
            },
            world_size=world_size,
        )
        if _rank_payloads_have_failure(materialize_payloads):
            if rank == 0:
                logging.warning(
                    "VLMEval online benchmark %s failed during rank-0 materialization: %s",
                    benchmark["name"],
                    _rank_payload_failure_summary(materialize_payloads),
                )
                aggregated[f"{benchmark_prefix}/failed"] = 1.0
                aggregated[f"{benchmark_prefix}/prepare_seconds_max"] = _rank_payload_numeric_max(
                    materialize_payloads,
                    "prepare_seconds",
                )
            continue

        rank0_materialize_payload = next(
            (payload for payload in materialize_payloads if payload.get("rank") == 0),
            {},
        )
        rank0_cache_dir = rank0_materialize_payload.get("prepared_cache_dir")
        prepared_cache_dir = str(rank0_cache_dir) if isinstance(rank0_cache_dir, str) and rank0_cache_dir else None
        rank0_cache_fingerprint = rank0_materialize_payload.get("prepared_cache_fingerprint")
        if isinstance(rank0_cache_fingerprint, str) and rank0_cache_fingerprint:
            prepared_cache_fingerprint = rank0_cache_fingerprint
        rank0_cache_auth = rank0_materialize_payload.get("prepared_cache_auth")
        prepared_cache_auth = dict(rank0_cache_auth) if isinstance(rank0_cache_auth, Mapping) else None
        rank0_subset_positions = rank0_materialize_payload.get("prepared_subset_positions")
        try:
            prepared_subset_positions = _validated_subset_positions(
                rank0_subset_positions,
                source="the rank-0 collective",
            )
        except ValueError as exc:
            prepared_subset_positions = None
            logging.warning("Rank 0 did not publish valid VLMEval subset positions: %s", exc)
        rank0_data_sha256 = rank0_materialize_payload.get("prepared_data_sha256")
        prepared_data_sha256 = (
            rank0_data_sha256
            if isinstance(rank0_data_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", rank0_data_sha256) is not None
            else None
        )
        if prepared_data_sha256 is None:
            if rank == 0:
                logging.warning(
                    "VLMEval online benchmark %s has no authenticated selected-data digest; refusing completion.",
                    benchmark["name"],
                )
                aggregated[f"{benchmark_prefix}/failed"] = 1.0
                aggregated[f"{benchmark_prefix}/prepared_data_identity_failed"] = 1.0
            continue
        prepared_cache_was_warm = bool(rank0_materialize_payload.get("prepared_cache_hit", False))
        prepared_cache_publish_failed = prepared_cache_dir is None or prepared_cache_auth is None
        materialize_seconds = float(rank0_materialize_payload.get("prepare_seconds", 0.0))

        if rank != 0 and prepared_cache_dir is not None and prepared_cache_auth is not None:
            cache_load_start = time.perf_counter()
            try:
                dataset_class = _resolve_prepared_dataset_class(benchmark)
                dataset, _ = _load_prepared_dataset_cache(
                    Path(prepared_cache_dir),
                    expected_fingerprint=prepared_cache_fingerprint,
                    expected_class=dataset_class,
                    expected_auth=prepared_cache_auth,
                )
                _canonicalize_vlmeval_eval_fields(dataset, benchmark)
            except Exception as exc:
                prepared_cache_fallback = True
                prepared_cache_load_error = f"{type(exc).__name__}: {exc}"
                logging.warning(
                    "Rank %s could not load prepared VLMEval cache %s; rebuilding locally: %s",
                    rank,
                    prepared_cache_dir,
                    exc,
                )
            else:
                prepared_cache_load_seconds = time.perf_counter() - cache_load_start

        try:
            _prepare_benchmark_runtime_requirements(benchmark)
            benchmark_dir.mkdir(parents=True, exist_ok=True)
            if dataset is None:
                prepared_cache_fallback = True
                if prepared_cache_dir is not None and prepared_cache_auth is not None:
                    raise RuntimeError(
                        "Authenticated VLMEval cache loading failed; refusing mutable-source fallback: "
                        f"{prepared_cache_load_error or 'unknown cache error'}"
                    )
                if prepared_subset_positions is None:
                    raise ValueError("Rank 0 did not publish authenticated VLMEval subset positions for fallback.")
                if prepared_data_sha256 is None:
                    raise ValueError("Rank 0 did not publish an authenticated VLMEval selected-data digest.")
                dataset = build_vlmeval_dataset(build_benchmark)
                _canonicalize_vlmeval_eval_fields(dataset, benchmark)
                subset_benchmark = dict(benchmark)
                subset_benchmark["write_subset_manifest"] = False
                subset_benchmark["_replay_subset_positions"] = prepared_subset_positions
                _apply_dataset_subset(dataset, subset_benchmark)
                fallback_data_sha256 = _prepared_dataset_data_digest(_require_prepared_dataset_data(dataset))
                if fallback_data_sha256 != prepared_data_sha256:
                    raise ValueError(
                        "VLMEval fallback rows differ from rank 0's authenticated selected data: "
                        f"{fallback_data_sha256} != {prepared_data_sha256}."
                    )
            dataset_name = str(getattr(dataset, "dataset_name", benchmark["dataset_name"]))
            full_data = _copy_vlmeval_data(getattr(dataset, "data", []))
            full_sample_count = _data_length(full_data)
            if rank == 0:
                staged_image_rows, repaired_image_files = _stage_vlmeval_image_media(dataset, full_data)
                staged_video_files, repaired_video_files, repaired_video_frame_files = _stage_vlmeval_video_media(
                    dataset,
                    full_data,
                )
                if repaired_image_files:
                    logging.warning(
                        "VLMEval online benchmark %s repaired %s unreadable image cache files before inference.",
                        benchmark["name"],
                        repaired_image_files,
                    )
                if repaired_video_files or repaired_video_frame_files:
                    logging.warning(
                        "VLMEval online benchmark %s repaired %s unreadable video cache files and %s unreadable "
                        "frame cache files before inference.",
                        benchmark["name"],
                        repaired_video_files,
                        repaired_video_frame_files,
                    )
            shard_positions = list(range(rank, full_sample_count, world_size))
            dataset.data = _select_data_positions(full_data, shard_positions)
            shard_sample_count = _data_length(dataset.data)
            benchmark_temperature = _resolve_benchmark_temperature(benchmark, temperature)
            benchmark_do_sample = _resolve_benchmark_do_sample(
                benchmark,
                do_sample,
                resolved_temperature=benchmark_temperature,
            )
            adapter.set_generation_config(
                max_new_tokens=_resolve_benchmark_max_new_tokens(benchmark, max_new_tokens),
                do_sample=benchmark_do_sample,
                temperature=benchmark_temperature,
            )
            adapter.set_video_default_kwargs(_resolve_benchmark_video_default_kwargs(benchmark))
            adapter.reset_generation_records()
            candidate_evaluate = getattr(dataset, "evaluate", None)
            if not callable(candidate_evaluate):
                raise TypeError(f"VLMEval dataset {type(dataset).__name__} has no callable evaluate implementation.")
            dataset_evaluate_callable = candidate_evaluate
            benchmark_code_identity = _vlmeval_code_identity(
                infer_data_job=infer_data_job,
                infer_data_job_video=infer_data_job_video,
                score_parser=score_parser_callable,
                dataset_evaluate=dataset_evaluate_callable,
                dataset_evaluate_instance=dataset,
                prepared_data_sha256=prepared_data_sha256,
                vlmeval_metric_root=vlmeval_metric_root,
                vlmevalkit_path=vlmevalkit_path,
            )
        except Exception as exc:
            prepare_error = f"{type(exc).__name__}: {exc}"
            logging.exception("VLMEval online benchmark %s preparation failed on rank %s.", benchmark["name"], rank)
        prepare_seconds = time.perf_counter() - prepare_start

        prepare_payloads = _gather_vlmeval_rank_payloads(
            {
                "rank": rank,
                "phase": "prepare",
                "ok": prepare_error is None,
                "error": prepare_error,
                "prepare_seconds": prepare_seconds,
                "prepared_cache_load_seconds": prepared_cache_load_seconds,
                "prepared_cache_fallback": int(prepared_cache_fallback),
                "staged_image_rows": staged_image_rows,
                "repaired_image_files": repaired_image_files,
                "staged_video_files": staged_video_files,
                "repaired_video_files": repaired_video_files,
                "repaired_video_frame_files": repaired_video_frame_files,
                "code_identity_sha256": (
                    benchmark_code_identity.get("identity_sha256") if benchmark_code_identity is not None else None
                ),
            },
            world_size=world_size,
        )
        benchmark_code_identity_digests = [payload.get("code_identity_sha256") for payload in prepare_payloads]
        benchmark_code_identity_mismatch = not all(
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
            for digest in benchmark_code_identity_digests
        ) or any(digest != benchmark_code_identity_digests[0] for digest in benchmark_code_identity_digests[1:])
        if _rank_payloads_have_failure(prepare_payloads) or benchmark_code_identity_mismatch:
            if rank == 0:
                failure_summary = _rank_payload_failure_summary(prepare_payloads)
                if benchmark_code_identity_mismatch:
                    failure_summary = (
                        f"{failure_summary}; " if failure_summary else ""
                    ) + f"ranks resolved different benchmark scorer identities: {benchmark_code_identity_digests}"
                logging.warning(
                    "VLMEval online benchmark %s failed before inference: %s",
                    benchmark["name"],
                    failure_summary,
                )
                aggregated[f"{benchmark_prefix}/failed"] = 1.0
                aggregated[f"{benchmark_prefix}/prepare_seconds_max"] = _rank_payload_numeric_max(
                    prepare_payloads,
                    "prepare_seconds",
                )
            continue

        assert dataset is not None
        assert full_data is not None
        assert dataset_evaluate_callable is not None
        assert benchmark_code_identity is not None
        shard_result_file: str | None = None
        inference_error: str | None = None
        inference_start = time.perf_counter()
        try:
            shard_dir = benchmark_dir / f"rank_{rank:05d}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            if shard_sample_count > 0:
                with _vlmeval_distributed_env(rank=0, world_size=1):
                    if _is_vlmeval_video_dataset(dataset):
                        infer_data_job_video(
                            adapter,
                            work_dir=str(shard_dir),
                            model_name=model_name,
                            dataset=dataset,
                            result_file_name=_result_file_name_from_work_dir(shard_dir, model_name, dataset_name),
                            verbose=verbose,
                            api_nproc=max(1, int(api_nproc)),
                            use_vllm=False,
                        )
                    else:
                        infer_data_job(
                            adapter,
                            work_dir=str(shard_dir),
                            model_name=model_name,
                            dataset=dataset,
                            verbose=verbose,
                            api_nproc=max(1, int(api_nproc)),
                            ignore_failed=False,
                            use_vllm=False,
                        )
                shard_result_file = _result_file_from_work_dir(shard_dir, model_name, dataset_name)
            generated_sample_count = len(adapter.generation_records)
            media_identity_count = len(adapter.media_content_records)
            if generated_sample_count != shard_sample_count or media_identity_count != shard_sample_count:
                raise ValueError(
                    "VLMEval current-call generation coverage mismatch: "
                    f"rank={rank}, generated={generated_sample_count}, media_identities={media_identity_count}, "
                    f"expected={shard_sample_count}."
                )
        except Exception as exc:
            inference_error = f"{type(exc).__name__}: {exc}"
            logging.exception("VLMEval online benchmark %s inference failed on rank %s.", benchmark["name"], rank)
        inference_seconds = time.perf_counter() - inference_start

        positioned_generation_records: list[dict[str, object]] = []
        if inference_error is None:
            for selected_position, generation_record, media_content_identity in zip(
                shard_positions,
                adapter.generation_records,
                adapter.media_content_records,
                strict=True,
            ):
                positioned_generation_records.append(
                    {
                        **dict(generation_record),
                        "selected_position": selected_position,
                        "media_content_identity": media_content_identity,
                    }
                )

        inference_payloads = _gather_vlmeval_rank_payloads(
            {
                "rank": rank,
                "phase": "inference",
                "ok": inference_error is None,
                "error": inference_error,
                "result_file": shard_result_file,
                "records": positioned_generation_records,
                "num_samples": shard_sample_count,
                "inference_seconds": inference_seconds,
            },
            world_size=world_size,
        )
        generation_records: list[dict[str, object]] = []
        for payload in inference_payloads:
            records = payload.get("records", [])
            if isinstance(records, list):
                generation_records.extend(dict(record) for record in records if isinstance(record, dict))
        generation_summary = _summarize_generation_records(generation_records)

        if _rank_payloads_have_failure(inference_payloads):
            if rank == 0:
                logging.warning(
                    "VLMEval online benchmark %s failed during inference: %s",
                    benchmark["name"],
                    _rank_payload_failure_summary(inference_payloads),
                )
                aggregated[f"{benchmark_prefix}/failed"] = 1.0
                aggregated[f"{benchmark_prefix}/prepare_seconds_max"] = _rank_payload_numeric_max(
                    prepare_payloads,
                    "prepare_seconds",
                )
                aggregated[f"{benchmark_prefix}/inference_seconds_max"] = _rank_payload_numeric_max(
                    inference_payloads,
                    "inference_seconds",
                )
            continue
        if rank != 0:
            continue

        try:
            dataset.data = _copy_vlmeval_data(full_data)
            subset_manifest_path = benchmark_dir / "subset_manifest.json"
            if not subset_manifest_path.is_file():
                raise FileNotFoundError(f"VLMEval benchmark {benchmark['name']!r} has no executed subset manifest.")
            subset_manifest_bytes = subset_manifest_path.read_bytes()
            subset_manifest = json.loads(subset_manifest_bytes)
            if not isinstance(subset_manifest, dict):
                raise TypeError("VLMEval executed subset manifest must be a JSON object.")
            subset_manifest_file_sha256 = hashlib.sha256(subset_manifest_bytes).hexdigest()
            sample_manifest_sha256 = _subset_sample_identity_sha256(subset_manifest, selected_data=full_data)
            media_manifest = _build_executed_media_manifest(
                dataset_name=dataset_name,
                subset_manifest=subset_manifest,
                selected_data=full_data,
                generation_records=generation_records,
            )
            media_manifest_path = benchmark_dir / "media_manifest.json"
            _write_json_atomic(media_manifest_path, media_manifest)
            media_manifest_sha256 = str(media_manifest["identity_sha256"])
            protocol_identity = _vlmeval_generation_protocol_identity(
                benchmark=benchmark,
                adapter=adapter,
                prepared_data_sha256=prepared_data_sha256,
                media_manifest_sha256=media_manifest_sha256,
            )
            shard_result_files = [
                str(payload["result_file"])
                for payload in inference_payloads
                if isinstance(payload.get("result_file"), str) and payload.get("result_file")
            ]
            merge_start = time.perf_counter()
            result_file = _merge_vlmeval_shard_results(
                full_data=full_data,
                shard_result_files=shard_result_files,
                merged_result_file=_result_file_from_work_dir(benchmark_dir, model_name, dataset_name),
                benchmark=benchmark,
            )
            merge_seconds = time.perf_counter() - merge_start
            evaluate_kwargs = _build_evaluate_kwargs(
                benchmark,
                judge=judge,
                judge_args=judge_args,
                judge_nproc=judge_nproc,
            )
            prepare_seconds_max = _rank_payload_numeric_max(prepare_payloads, "prepare_seconds")
            inference_seconds_max = _rank_payload_numeric_max(inference_payloads, "inference_seconds")
            aggregated[f"{benchmark_prefix}/prepared_cache_hit"] = float(prepared_cache_was_warm)
            aggregated[f"{benchmark_prefix}/prepared_cache_publish_failed"] = float(prepared_cache_publish_failed)
            aggregated[f"{benchmark_prefix}/prepared_cache_load_seconds_max"] = _rank_payload_numeric_max(
                prepare_payloads,
                "prepared_cache_load_seconds",
            )
            aggregated[f"{benchmark_prefix}/prepared_cache_fallback_ranks"] = float(
                _rank_payload_positive_count(prepare_payloads, "prepared_cache_fallback")
            )
            aggregated[f"{benchmark_prefix}/staged_image_rows"] = _rank_payload_numeric_max(
                prepare_payloads,
                "staged_image_rows",
            )
            aggregated[f"{benchmark_prefix}/repaired_image_files"] = _rank_payload_numeric_max(
                prepare_payloads,
                "repaired_image_files",
            )
            aggregated[f"{benchmark_prefix}/staged_video_files"] = _rank_payload_numeric_max(
                prepare_payloads,
                "staged_video_files",
            )
            aggregated[f"{benchmark_prefix}/repaired_video_files"] = _rank_payload_numeric_max(
                prepare_payloads,
                "repaired_video_files",
            )
            aggregated[f"{benchmark_prefix}/repaired_video_frame_files"] = _rank_payload_numeric_max(
                prepare_payloads,
                "repaired_video_frame_files",
            )
            aggregated[f"{benchmark_prefix}/materialize_seconds"] = materialize_seconds
            if _benchmark_requires_configured_judge(benchmark) and not _has_configured_judge_model(evaluate_kwargs):
                eval_seconds_no_prepare = inference_seconds_max + merge_seconds
                logging.warning(
                    "VLMEval online benchmark %s requires a judge model; skipping scoring because no judge is "
                    "configured.",
                    benchmark["name"],
                )
                aggregated[f"{benchmark_prefix}/failed"] = 1.0
                aggregated[f"{benchmark_prefix}/judge_required"] = 1.0
                aggregated[f"{benchmark_prefix}/score_skipped_no_judge"] = 1.0
                aggregated[f"{benchmark_prefix}/num_samples"] = float(full_sample_count)
                aggregated[f"{benchmark_prefix}/configured_max_new_tokens"] = float(adapter.max_new_tokens)
                aggregated[f"{benchmark_prefix}/max_new_tokens"] = generation_summary.get(
                    "effective_max_new_tokens_max",
                    float(adapter.max_new_tokens),
                )
                aggregated[f"{benchmark_prefix}/do_sample"] = float(adapter.do_sample)
                aggregated[f"{benchmark_prefix}/temperature"] = float(adapter.temperature)
                aggregated[f"{benchmark_prefix}/prepare_seconds_max"] = prepare_seconds_max
                aggregated[f"{benchmark_prefix}/inference_seconds_max"] = inference_seconds_max
                aggregated[f"{benchmark_prefix}/inference_seconds_mean"] = _rank_payload_numeric_mean(
                    inference_payloads,
                    "inference_seconds",
                )
                aggregated[f"{benchmark_prefix}/active_inference_ranks"] = float(
                    _rank_payload_positive_count(inference_payloads, "num_samples"),
                )
                aggregated[f"{benchmark_prefix}/merge_seconds"] = merge_seconds
                aggregated[f"{benchmark_prefix}/score_seconds"] = 0.0
                aggregated[f"{benchmark_prefix}/eval_seconds_no_prepare"] = eval_seconds_no_prepare
                aggregated[f"{benchmark_prefix}/eval_seconds_per_sample_no_prepare"] = eval_seconds_no_prepare / max(
                    1,
                    full_sample_count,
                )
                aggregated[f"{benchmark_prefix}/wall_seconds_including_prepare"] = (
                    prepare_seconds_max + eval_seconds_no_prepare
                )
                for metric_name, metric_value in sorted(generation_summary.items()):
                    metric_key = _sanitize_metric_part(metric_name)
                    aggregated[f"{benchmark_prefix}/{metric_key}"] = float(metric_value)
                continue
            score_start = time.perf_counter()
            current_code_identity = _vlmeval_code_identity(
                infer_data_job=infer_data_job,
                infer_data_job_video=infer_data_job_video,
                score_parser=score_parser_callable,
                dataset_evaluate=dataset_evaluate_callable,
                dataset_evaluate_instance=dataset,
                prepared_data_sha256=prepared_data_sha256,
                vlmeval_metric_root=vlmeval_metric_root,
                vlmevalkit_path=vlmevalkit_path,
            )
            if current_code_identity.get("identity_sha256") != benchmark_code_identity.get("identity_sha256"):
                raise ValueError("VLMEval scorer executable state changed between preparation and scoring.")
            score = _evaluate_dataset(
                dataset_evaluate_callable,
                result_file,
                benchmark,
                judge=judge,
                judge_args=judge_args,
                judge_nproc=judge_nproc,
            )
            flattened_scores = _flatten_numeric_scores(score)
            overall_score = None
            if use_vlmeval_metric_score_parser:
                overall_score = _select_vlmeval_metric_overall_score(
                    score,
                    dataset_name=dataset_name,
                    score_parser=score_parser_callable,
                )
            if overall_score is None:
                overall_score = _select_overall_score(flattened_scores)
            require_overall_score, overall_score_range = _resolve_vlmeval_score_contract(benchmark)
            try:
                overall_score = _validate_vlmeval_scores(
                    flattened_scores,
                    overall_score,
                    require_overall_score=require_overall_score,
                    overall_score_range=overall_score_range,
                )
            except ValueError:
                aggregated[f"{benchmark_prefix}/score_validation_failed"] = 1.0
                raise
            score_seconds = time.perf_counter() - score_start
            eval_seconds_no_prepare = inference_seconds_max + merge_seconds + score_seconds
            aggregated[f"{benchmark_prefix}/failed"] = 0.0
            aggregated[f"{benchmark_prefix}/num_samples"] = float(full_sample_count)
            aggregated[f"{benchmark_prefix}/configured_max_new_tokens"] = float(adapter.max_new_tokens)
            aggregated[f"{benchmark_prefix}/max_new_tokens"] = generation_summary.get(
                "effective_max_new_tokens_max",
                float(adapter.max_new_tokens),
            )
            aggregated[f"{benchmark_prefix}/do_sample"] = float(adapter.do_sample)
            aggregated[f"{benchmark_prefix}/temperature"] = float(adapter.temperature)
            aggregated[f"{benchmark_prefix}/prepare_seconds_max"] = prepare_seconds_max
            aggregated[f"{benchmark_prefix}/inference_seconds_max"] = inference_seconds_max
            aggregated[f"{benchmark_prefix}/inference_seconds_mean"] = _rank_payload_numeric_mean(
                inference_payloads,
                "inference_seconds",
            )
            aggregated[f"{benchmark_prefix}/active_inference_ranks"] = float(
                _rank_payload_positive_count(inference_payloads, "num_samples"),
            )
            aggregated[f"{benchmark_prefix}/merge_seconds"] = merge_seconds
            aggregated[f"{benchmark_prefix}/score_seconds"] = score_seconds
            aggregated[f"{benchmark_prefix}/eval_seconds_no_prepare"] = eval_seconds_no_prepare
            aggregated[f"{benchmark_prefix}/eval_seconds_per_sample_no_prepare"] = eval_seconds_no_prepare / max(
                1,
                full_sample_count,
            )
            aggregated[f"{benchmark_prefix}/wall_seconds_including_prepare"] = (
                prepare_seconds_max + eval_seconds_no_prepare
            )
            for metric_name, metric_value in sorted(generation_summary.items()):
                metric_key = _sanitize_metric_part(metric_name)
                aggregated[f"{benchmark_prefix}/{metric_key}"] = float(metric_value)
            for metric_name, metric_value in sorted(flattened_scores.items()):
                metric_key = _sanitize_metric_part(metric_name)
                aggregated[f"{benchmark_prefix}/{metric_key}"] = float(metric_value)
            if overall_score is not None:
                aggregated[f"{benchmark_prefix}/overall_score"] = overall_score
            aggregated[f"{benchmark_prefix}/sample_manifest_sha256_52"] = _sha256_as_exact_float(sample_manifest_sha256)
            aggregated[f"{benchmark_prefix}/media_manifest_sha256_52"] = _sha256_as_exact_float(media_manifest_sha256)
            protocol_sha256 = str(protocol_identity["identity_sha256"])
            scorer_sha256 = str(benchmark_code_identity["identity_sha256"])
            aggregated[f"{benchmark_prefix}/protocol_sha256_52"] = _sha256_as_exact_float(protocol_sha256)
            aggregated[f"{benchmark_prefix}/scorer_sha256_52"] = _sha256_as_exact_float(scorer_sha256)
            benchmark_artifacts[benchmark_name] = {
                "status": "complete",
                "dataset_name": dataset_name,
                "sample_count": full_sample_count,
                "generation_record_count": len(generation_records),
                "subset_manifest_path": str(subset_manifest_path),
                "subset_manifest_file_sha256": subset_manifest_file_sha256,
                "sample_manifest_sha256": sample_manifest_sha256,
                "media_manifest_path": str(media_manifest_path),
                "media_manifest_sha256": media_manifest_sha256,
                "media_manifest": media_manifest,
                "prepared_data_sha256": prepared_data_sha256,
                "protocol_identity": protocol_identity,
                "code_identity": benchmark_code_identity,
                "result_path": result_file,
                "overall_score": overall_score,
                "scores": dict(sorted(flattened_scores.items())),
            }
        except Exception:
            logging.exception("VLMEval online benchmark %s scoring failed; continuing.", benchmark["name"])
            aggregated[f"{benchmark_prefix}/failed"] = 1.0

    if rank == 0:
        invocation_manifest: dict[str, object] = {
            "schema_version": 2,
            "iteration": int(iteration),
            "invocation_id": invocation_id,
            "model_name": model_name,
            "output_path": str(iteration_root),
            "code_identity": code_identity,
            "benchmarks": benchmark_artifacts,
        }
        invocation_manifest["identity_sha256"] = _sha256_bytes(_json_payload_bytes(invocation_manifest))
        _write_json_atomic(iteration_root / "invocation_manifest.json", invocation_manifest)

    return aggregated
