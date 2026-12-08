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

from __future__ import annotations

from cosmos_framework.evaluation.tokenizer.visual.offline.common import TOKENBENCH_RUNTIME_PRESETS, Any


def get_tokenbench_runtime_settings(runtime_preset: str) -> dict[str, int] | None:
    """Return the runtime override settings for one TokenBench preset."""
    try:
        runtime_settings = TOKENBENCH_RUNTIME_PRESETS[runtime_preset]
    except KeyError as exc:
        raise ValueError(f"Unsupported TokenBench runtime preset: {runtime_preset}") from exc
    return None if runtime_settings is None else dict(runtime_settings)


def capture_tokenbench_runtime_settings(model: Any) -> dict[str, int] | None:
    """Capture the model's current TokenBench-relevant runtime settings."""
    network = getattr(model, "network", None)
    if network is None or not hasattr(network, "num_sample_frames_batch_size"):
        return None
    return {
        "encoder_batch_frames": int(getattr(network, "num_sample_frames_batch_size")),
        "decoder_window_frames": int(
            getattr(network, "inference_num_sample_frames_batch_size", getattr(network, "num_sample_frames_batch_size"))
        ),
        "decoder_stride_frames": int(
            getattr(network, "inference_num_sample_frames_stride", getattr(network, "num_sample_frames_stride"))
        ),
        "decoder_cache_frames": int(getattr(network, "inference_kv_cache_size", 0)),
    }


def apply_tokenbench_runtime_settings(model: Any, settings: dict[str, int]) -> None:
    """Apply encoder and decoder runtime chunk settings to the tokenizer model."""
    network = getattr(model, "network", None)
    if network is None or not hasattr(network, "num_sample_frames_batch_size"):
        return
    network.num_sample_frames_batch_size = int(settings["encoder_batch_frames"])
    if hasattr(network, "inference_num_sample_frames_batch_size"):
        network.inference_num_sample_frames_batch_size = int(settings["decoder_window_frames"])
    if hasattr(network, "inference_num_sample_frames_stride"):
        network.inference_num_sample_frames_stride = int(settings["decoder_stride_frames"])
    if hasattr(network, "inference_kv_cache_size"):
        network.inference_kv_cache_size = int(settings["decoder_cache_frames"])


def maybe_apply_restorable_tokenbench_runtime_override(
    model: Any,
    original_runtime_settings: dict[str, int] | None,
    runtime_override_settings: dict[str, int] | None,
) -> bool:
    """Apply a runtime override only when the original settings can be restored later."""
    if original_runtime_settings is None or runtime_override_settings is None:
        return False
    apply_tokenbench_runtime_settings(model, runtime_override_settings)
    return True


__all__ = [
    "apply_tokenbench_runtime_settings",
    "capture_tokenbench_runtime_settings",
    "get_tokenbench_runtime_settings",
    "maybe_apply_restorable_tokenbench_runtime_override",
]
