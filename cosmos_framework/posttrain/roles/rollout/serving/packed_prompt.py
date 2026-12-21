# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lossless transport of a recipe packer's native vLLM prompt to the service renderer."""

from __future__ import annotations

import math
from typing import Any

import msgpack
import numpy as np
from PIL import Image, ImageMode

_IMAGE, _ARRAY, _TENSOR, _TUPLE = range(1, 5)
_PROMPT_FIELDS = {"prompt", "prompt_token_ids", "multi_modal_data", "multi_modal_uuids", "mm_processor_kwargs"}
_TENSOR_DTYPES = {
    "bool",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
}


def _pack(value: Any) -> bytes:
    return msgpack.packb(value, default=_encode, use_bin_type=True, strict_types=True)


def _encode(value: Any) -> msgpack.ExtType:
    if isinstance(value, tuple):
        # A native vLLM video and its metadata are a tuple. Lists also occur as frame sequences.
        return msgpack.ExtType(_TUPLE, _pack(list(value)))
    if isinstance(value, Image.Image):
        palette = list(value.palette.getdata()) if value.palette is not None else None
        info = {key: value.info[key] for key in ("exif", "transparency", "icc_profile") if key in value.info}
        if exif := value.getexif():
            info["exif"] = exif.tobytes()
        return msgpack.ExtType(_IMAGE, _pack([value.mode, list(value.size), value.tobytes(), palette, info]))
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "buifc":
            raise ValueError(f"unsupported media array dtype {value.dtype}")
        return msgpack.ExtType(_ARRAY, _pack([value.dtype.str, list(value.shape), value.tobytes(order="C")]))
    import torch

    if isinstance(value, torch.Tensor):
        name = str(value.dtype).removeprefix("torch.")
        if name not in _TENSOR_DTYPES:
            raise ValueError(f"unsupported media tensor dtype {name}")
        tensor = value.detach().cpu().contiguous()  # [*media_shape]
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()  # [N_bytes]
        return msgpack.ExtType(_TENSOR, _pack([name, list(tensor.shape), raw]))
    raise TypeError(f"unsupported native rollout prompt field of type {type(value).__name__}")


def _unpack(payload: bytes) -> Any:
    return msgpack.unpackb(payload, raw=False, ext_hook=_decode)


def _decode(code: int, payload: bytes) -> Any:
    if code == _TUPLE:
        items = _unpack(payload)
        if not isinstance(items, list):
            raise ValueError("invalid native prompt tuple")
        return tuple(items)
    if code == _IMAGE:
        mode, size, pixels, palette, info = _unpack(payload)
        width, height = size
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError("invalid native image dimensions")
        spec = ImageMode.getmode(mode)
        stride = (width + 7) // 8 if mode == "1" else width * len(spec.bands) * np.dtype(spec.typestr).itemsize
        if not isinstance(pixels, bytes) or len(pixels) != height * stride:
            raise ValueError("native image byte count differs from its dimensions")
        image = Image.frombytes(mode, (width, height), pixels)
        if palette is not None:
            palette_mode, data = palette
            image.putpalette(data, rawmode=palette_mode)
        image.info.update(info)
        return image
    if code not in (_ARRAY, _TENSOR):
        raise ValueError(f"unknown native rollout prompt extension {code}")
    name, shape, raw = _unpack(payload)
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape) or not isinstance(raw, bytes):
        raise ValueError("invalid native media shape or payload")
    if code == _ARRAY:
        dtype = np.dtype(name)
        if dtype.kind not in "buifc" or len(raw) != math.prod(shape) * dtype.itemsize:
            raise ValueError("native array byte count differs from shape and dtype")
        return np.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
    import torch

    tensor_dtype = getattr(torch, name, None) if name in _TENSOR_DTYPES else None
    if not isinstance(tensor_dtype, torch.dtype) or len(raw) != math.prod(shape) * tensor_dtype.itemsize:
        raise ValueError("native tensor byte count differs from shape and dtype")
    if not raw:
        return torch.empty(shape, dtype=tensor_dtype)  # [*media_shape]
    return torch.frombuffer(bytearray(raw), dtype=tensor_dtype).reshape(shape)  # [*media_shape]


def _check_prompt(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - _PROMPT_FIELDS:
        raise ValueError("invalid fields in a native single-turn rollout prompt")
    if ("prompt" in value) == ("prompt_token_ids" in value):
        raise ValueError("native rollout prompt needs exactly one of prompt or prompt_token_ids")
    if "prompt" in value and not isinstance(value["prompt"], str):
        raise ValueError("native rollout prompt text must be a string")
    if "prompt_token_ids" in value:
        ids = value["prompt_token_ids"]
        if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("invalid native rollout prompt token IDs")
    return value


def encode_packed_prompt(prompt: dict[str, Any]) -> bytes:
    """Encode raw processor inputs, including pixel types, ordered UUIDs and video clocks."""
    return _pack(_check_prompt(prompt))


def decode_packed_prompt(payload: bytes) -> dict[str, Any]:
    """Decode the finite set of supported media types without deserializing Python objects."""
    return _check_prompt(_unpack(payload))
