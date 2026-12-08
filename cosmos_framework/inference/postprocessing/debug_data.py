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

"""The ``--debug`` dumps of the original inference entry (``sample_data.*`` / ``output.*``) and their comparison."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
from PIL import Image

from cosmos_framework.data.sequence_packing import SequencePlan

_IMAGE_KEY = "images"
_VIDEO_KEY = "video"
_UNCONDITIONED_MODES = ("t2i", "t2v")
_CONDITIONED_MODES = ("i2v", "v2v")
_EDITING_MODES = ("i2i", "vedit")
_MODES = _UNCONDITIONED_MODES + _CONDITIONED_MODES + _EDITING_MODES


def save_data(data: dict[str, Any], *, output_dir: Path, output_name: str) -> list[Path]:
    """The original ``OmniInference.save_data``: tensors to ``<name>.safetensors``, the rest to ``<name>.pickle``."""
    files = []
    data_tensors = {}
    data_pickle = {}
    for k, v in data.items():
        if k == "action_processing_record":
            continue
        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], torch.Tensor):
            for i, x in enumerate(v):
                data_tensors[f"{k}[{i}]"] = x
        elif isinstance(v, torch.Tensor):
            data_tensors[k] = v
        else:
            data_pickle[k] = v
    if data_tensors:
        tensors_file = output_dir / f"{output_name}.safetensors"
        safetensors.torch.save_file({k: v.detach().cpu().contiguous() for k, v in data_tensors.items()}, tensors_file)
        files.append(tensors_file)
    if data_pickle:
        pickle_file = output_dir / f"{output_name}.pickle"
        with pickle_file.open("wb") as f:
            pickle.dump(data_pickle, f)
        files.append(pickle_file)
    return files


def legacy_sample_data(
    *,
    mode: str,
    captions: list[str],
    negative_captions: list[str] | None = None,
    height: int,
    width: int,
    num_frames: int,
    fps: float,
    num_outputs: int = 1,
    conditioning: torch.Tensor | None = None,
    condition_frame_indexes: list[int] | None = None,
    editing_source: torch.Tensor | None = None,
    edited_first_frame: torch.Tensor | None = None,
    system_prompt: str | None = None,
    sequence_plan: Any | None = None,
    prompt_upsampling_image: Any | None = None,
    device: torch.device | str = "cpu",
    caption_key: str = "ai_caption",
    negative_caption_key: str = "neg_ai_caption",
    t5_text_embeddings: torch.Tensor | None = None,
) -> dict[str, Any]:
    """The original per-sample ``data_batch`` of ``mode`` as ``--debug`` dumped it (``sample_data.*``).

    ``t5_text_embeddings``: the placeholder the route already drew for the sample (``preprocessing.legacy_rng``), reused so
    the dump draws nothing from the default generator (the original saved the batch it had drawn; RF-032-7 S4). Without it
    the vision batch draws its own, as before.
    """
    if mode not in _MODES:
        raise ValueError(f"Unknown debug-dump mode {mode!r}; expected one of {list(_MODES)}.")
    device = torch.device(device)
    if mode in _EDITING_MODES:
        if editing_source is None:
            raise ValueError(f"{mode} needs the editing_source tensor (the original asserted a vision_path).")
        if editing_source.ndim != 4 or editing_source.shape[0] != 3:
            raise ValueError(f"editing_source must be a 4-D [3, T, H, W] tensor, got {tuple(editing_source.shape)}.")
        if editing_source.shape[1] != num_frames:
            raise ValueError(
                f"editing_source has {editing_source.shape[1]} frames but num_frames is {num_frames}; the original "
                "took the batch frame count from the source."
            )
        if tuple(editing_source.shape[-2:]) != (height, width):
            raise ValueError(
                f"editing_source spatial size {tuple(editing_source.shape[-2:])} does not match height/width "
                f"({height}, {width}); the original took the batch geometry from the source."
            )
        if mode == "i2i":
            out = _image_edit_batch(editing_source, height=height, width=width, batch_size=num_outputs, device=device)
        else:
            out = _video_edit_batch(
                editing_source, edited_first_frame=edited_first_frame, fps=fps, batch_size=num_outputs, device=device
            )
        if system_prompt is not None:
            out["system_prompt"] = system_prompt
    else:
        if mode in _CONDITIONED_MODES and conditioning is None:
            raise ValueError(f"{mode} needs the conditioning tensor (the original asserted a vision_path).")
        if mode in _UNCONDITIONED_MODES and conditioning is not None:
            raise ValueError(f"{mode} takes no conditioning tensor.")
        out = _vision_batch(
            conditioning,
            condition_frame_indexes=condition_frame_indexes,
            height=height,
            width=width,
            num_frames=num_frames,
            fps=fps,
            batch_size=num_outputs,
            sequence_plan=sequence_plan,
            device=device,
            t5_text_embeddings=t5_text_embeddings,
        )
    out[caption_key] = list(captions)
    if negative_captions:
        out[negative_caption_key] = list(negative_captions)
    if mode in _CONDITIONED_MODES and conditioning.ndim == 3:
        if prompt_upsampling_image is None:
            prompt_upsampling_image = _prompt_upsampling_image(conditioning)
        out["_prompt_upsampling_images"] = [prompt_upsampling_image.copy() for _ in out[caption_key]]
    return out


def _vision_batch(
    conditioning: torch.Tensor | None,
    *,
    condition_frame_indexes: list[int] | None,
    height: int,
    width: int,
    num_frames: int,
    fps: float,
    batch_size: int,
    sequence_plan: Any | None,
    device: torch.device,
    t5_text_embeddings: torch.Tensor | None = None,
) -> dict[str, Any]:
    # legacy: packages/cosmos3/cosmos3/inference.py:get_sample_data
    if t5_text_embeddings is not None:
        expected = (batch_size, 512, 1024)
        if tuple(t5_text_embeddings.shape) != expected or t5_text_embeddings.dtype is not torch.bfloat16:
            raise ValueError(
                f"t5_text_embeddings must be a bfloat16 tensor of shape {expected} (the sample's placeholder draw), got "
                f"{tuple(t5_text_embeddings.shape)} {t5_text_embeddings.dtype}."
            )
    input_vision_key = _IMAGE_KEY if num_frames == 1 else _VIDEO_KEY
    if conditioning is not None:
        # legacy: packages/cosmos3/cosmos3/vision.py:build_conditioned_video_batch
        if condition_frame_indexes is None:
            raise ValueError("conditioning needs condition_frame_indexes (inference.py:1326).")
        frames = conditioning if conditioning.ndim == 4 else conditioning.unsqueeze(1)
        if tuple(frames.shape[-2:]) != (height, width):
            raise ValueError(
                f"conditioning spatial size {tuple(frames.shape[-2:])} does not match height/width ({height}, {width})."
            )
        t_fill = min(frames.shape[1], num_frames)
        video_data = torch.zeros(1, 3, num_frames, height, width, dtype=torch.bfloat16, device=device)
        video_data[0, :, :t_fill] = frames[:, :t_fill].to(dtype=torch.bfloat16)
        if t_fill < num_frames:
            video_data[0, :, t_fill:] = video_data[0, :, t_fill - 1 : t_fill].expand(-1, num_frames - t_fill, -1, -1)
        video_tensor = [video_data if i == 0 else video_data.clone() for i in range(batch_size)]
        plans = sequence_plan
        if plans is None:
            plans = [
                SequencePlan(
                    has_text=True, has_vision=True, condition_frame_indexes_vision=list(condition_frame_indexes)
                )
                for _ in range(batch_size)
            ]
    else:
        video_tensor = [torch.zeros(1, 3, num_frames, height, width, device=device) for _ in range(batch_size)]
        plans = None
    out = {
        input_vision_key: video_tensor,
        "image_size": [
            torch.tensor([[height, width, height, width]], dtype=torch.float32, device=device)
            for _ in range(batch_size)
        ],
        # The sample's placeholder when the caller drew it (inference.py:2306, replayed by preprocessing.legacy_rng); the
        # dump then draws nothing. The fallback draw serves callers without a replay.
        "t5_text_embeddings": t5_text_embeddings.to(device=device)
        if t5_text_embeddings is not None
        else torch.randn(batch_size, 512, 1024, dtype=torch.bfloat16, device=device),
        "fps": torch.full((batch_size,), float(fps), device=device),
        "conditioning_fps": torch.full((batch_size,), float(fps), device=device),
        "num_frames": torch.full((batch_size,), num_frames, device=device),
        # A singleton -1 marks non-rig RGB without a physical camera offset (legacy T' f7c4262841e, inference.py:2314-2315).
        "view_indices_selection": torch.full((batch_size, 1), -1, dtype=torch.int64, device=device),  # [B,1]
        "is_preprocessed": True,
    }
    if plans is not None:
        out["sequence_plan"] = plans
    return out


def _image_edit_batch(
    conditioning_frames: torch.Tensor, *, height: int, width: int, batch_size: int, device: torch.device
) -> dict[str, Any]:
    # legacy: packages/cosmos3/cosmos3/vision.py:build_image_edit_batch
    image = conditioning_frames.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    image_size = torch.tensor([[height, width, height, width]], dtype=torch.float32, device=device)
    return {
        "dataset_name": "image_data",
        "images": [image if i == 0 else image.clone() for i in range(2 * batch_size)],
        "image_size": [image_size if i == 0 else image_size.clone() for i in range(2 * batch_size)],
        "num_frames": [torch.tensor([2], dtype=torch.int64, device=device) for _ in range(batch_size)],
        "num_vision_items_per_sample": [2 for _ in range(batch_size)],
        "is_preprocessed": True,
        "sequence_plan": [
            SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[]) for _ in range(batch_size)
        ],
    }


def _video_edit_batch(
    source_frames: torch.Tensor,
    *,
    edited_first_frame: torch.Tensor | None = None,
    fps: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    # legacy: packages/cosmos3/cosmos3/vision.py:build_video_edit_batch
    source = source_frames.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    target = torch.zeros_like(source)
    _, _, num_frames, h, w = source.shape
    if edited_first_frame is not None:
        if num_frames < 5 or edited_first_frame.shape != (3, 1, h, w):
            raise ValueError("Edited first frame must have shape [3,1,H,W] and leave generated frames after it")
        target[:, :, :1] = edited_first_frame.to(device=device, dtype=target.dtype)
    image_size = torch.tensor([[h, w, h, w]], dtype=torch.float32, device=device)
    return {
        "dataset_name": "video_editing",
        "video": [item if i == 0 else item.clone() for i in range(batch_size) for item in (source, target)],
        "image_size": [image_size if i == 0 else image_size.clone() for i in range(2 * batch_size)],
        "conditioning_fps": torch.full((batch_size,), float(fps), dtype=torch.float32, device=device),
        "num_frames": torch.full((batch_size,), num_frames, dtype=torch.int64, device=device),
        "num_vision_items_per_sample": [2 for _ in range(batch_size)],
        "is_preprocessed": True,
        "sequence_plan": [
            SequencePlan(
                has_text=True,
                has_vision=True,
                condition_frame_indexes_vision=[0] if edited_first_frame is not None else [],
                share_vision_temporal_positions=True,
            )
            for _ in range(batch_size)
        ],
    }


def _prompt_upsampling_image(conditioning: torch.Tensor) -> Image.Image:
    # legacy: packages/cosmos3/cosmos3/vision.py:load_prompt_upsampling_image
    pixels = ((conditioning.detach().to(device="cpu", dtype=torch.float64) + 1.0) * 127.5).round().clamp(0, 255)
    return Image.fromarray(pixels.to(torch.uint8).permute(1, 2, 0).contiguous().numpy(), mode="RGB")


_ALLOWED_PICKLE_GLOBALS = frozenset(
    {("builtins", name) for name in ("set", "frozenset", "bytearray", "complex", "range", "slice")}
    | {
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("copyreg", "_reconstructor"),
        ("_codecs", "encode"),
        ("PIL.Image", "Image"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch.storage", "_load_from_bytes"),
        ("torch", "Size"),
        ("torch", "device"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
    }
)
_TORCH_DTYPE_NAMES = frozenset(name for name in dir(torch) if isinstance(getattr(torch, name), torch.dtype))


class _ForeignObject:
    def __new__(cls, *args: Any, **kwargs: Any) -> _ForeignObject:
        instance = object.__new__(cls)
        instance.args = args
        instance.kwargs = kwargs
        instance.state = None
        return instance

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self.state = state


class _TolerantUnpickler(pickle.Unpickler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._foreign = {}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED_PICKLE_GLOBALS or (module == "torch" and name in _TORCH_DTYPE_NAMES):
            return super().find_class(module, name)
        if name not in self._foreign:
            self._foreign[name] = type(name, (_ForeignObject,), {"__module__": module})
        return self._foreign[name]


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return _TolerantUnpickler(handle).load()


def _describe(tensor: torch.Tensor) -> str:
    dtype = str(tensor.dtype).removeprefix("torch.")
    short = {"float32": "F32", "bfloat16": "BF16", "float16": "F16", "int64": "I64", "int32": "I32", "uint8": "U8"}
    return f"{short.get(dtype, dtype.upper())}[{','.join(str(n) for n in tensor.shape)}]"


def _same_bytes(original: torch.Tensor, current: torch.Tensor) -> bool:
    if original.dtype != current.dtype or original.shape != current.shape:
        return False
    return torch.equal(
        original.contiguous().reshape(-1).view(torch.uint8), current.contiguous().reshape(-1).view(torch.uint8)
    )


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _structural_differences(original: Any, current: Any, path: str) -> list[str]:
    for kind in (_ForeignObject, Image.Image, torch.Tensor):
        if isinstance(original, kind) != isinstance(current, kind):
            return [f"{path}: {type(original).__name__} vs {type(current).__name__}"]
    if isinstance(original, _ForeignObject):
        if type(original).__name__ != type(current).__name__:
            return [f"{path}: class {type(original).__name__} vs {type(current).__name__}"]
        return _structural_differences(original.args, current.args, f"{path}.args") + _structural_differences(
            original.state, current.state, f"{path}.state"
        )
    if isinstance(original, Image.Image):
        differences = []
        if original.size != current.size:
            differences.append(f"{path}: image size {original.size} vs {current.size}")
        if original.mode != current.mode:
            differences.append(f"{path}: image mode {original.mode} vs {current.mode}")
        if not differences and original.tobytes() != current.tobytes():
            differences.append(f"{path}: image pixels differ")
        return differences
    if isinstance(original, torch.Tensor):
        if _same_bytes(original, current):
            return []
        return [f"{path}: tensor {_describe(original)} vs {_describe(current)} differ"]
    if isinstance(original, dict) and isinstance(current, dict):
        differences = []
        only_original = [key for key in original if key not in current]
        only_current = [key for key in current if key not in original]
        if only_original:
            differences.append(f"{path}: keys only in original {only_original}")
        if only_current:
            differences.append(f"{path}: keys only in current {only_current}")
        for key in original:
            if key in current:
                differences += _structural_differences(original[key], current[key], f"{path}[{key!r}]")
        return differences
    if isinstance(original, (list, tuple)) and isinstance(current, (list, tuple)):
        if type(original) is not type(current):
            return [f"{path}: {type(original).__name__} vs {type(current).__name__}"]
        if len(original) != len(current):
            return [f"{path}: length {len(original)} vs {len(current)}"]
        return [
            line
            for index, (a, b) in enumerate(zip(original, current))
            for line in _structural_differences(a, b, f"{path}[{index}]")
        ]
    if type(original) is not type(current):
        return [f"{path}: {type(original).__name__} {_short(original)} vs {type(current).__name__} {_short(current)}"]
    if original != current:
        return [f"{path}: {_short(original)} vs {_short(current)}"]
    return []


def compare_debug_dumps(original: Path, current: Path) -> dict[str, Any]:
    """Compare two ``save_data`` dumps (``.safetensors`` paths): tensors bytewise, t5 by shape, pickles by structure."""
    original_tensors = safetensors.torch.load_file(str(original))
    current_tensors = safetensors.torch.load_file(str(current))
    tensor_keys = {
        "only_in_original": sorted(set(original_tensors) - set(current_tensors)),
        "only_in_current": sorted(set(current_tensors) - set(original_tensors)),
    }
    tensors = {}
    for key in sorted(set(original_tensors) & set(current_tensors)):
        a, b = original_tensors[key], current_tensors[key]
        if key == "t5_text_embeddings":
            compared, exact = "shape_dtype", a.dtype == b.dtype and a.shape == b.shape
        else:
            compared, exact = "bytes", _same_bytes(a, b)
        tensors[key] = {"compared": compared, "exact": exact, "original": _describe(a), "current": _describe(b)}
    original_pickle = Path(original).with_suffix(".pickle")
    current_pickle = Path(current).with_suffix(".pickle")
    pickle_report = {
        "original": original_pickle.exists(),
        "current": current_pickle.exists(),
        "equal": False,
        "differences": [],
    }
    if pickle_report["original"] and pickle_report["current"]:
        pickle_report["differences"] = _structural_differences(
            _load_pickle(original_pickle), _load_pickle(current_pickle), "pickle"
        )
        pickle_report["equal"] = not pickle_report["differences"]
    elif not pickle_report["original"] and not pickle_report["current"]:
        pickle_report["equal"] = True
    else:
        pickle_report["differences"] = ["pickle: present on one side only"]
    exact = (
        not tensor_keys["only_in_original"]
        and not tensor_keys["only_in_current"]
        and all(entry["exact"] for entry in tensors.values())
        and pickle_report["equal"]
    )
    return {"exact": exact, "tensor_keys": tensor_keys, "tensors": tensors, "pickle": pickle_report}
