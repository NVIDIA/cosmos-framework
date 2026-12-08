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

"""The original's vision-codec flags on the route (RF-033-4): texts, order and the compile host, without a GPU."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.inference.codecs.wan import WanVideoCodec
from cosmos_framework.inference.optimization import vae_compile
from cosmos_framework.inference.optimization.vae_compile import (
    DECODE_COMPILE_UNSUPPORTED_MESSAGE,
    ENCODE_COMPILE_RESOLUTION_MESSAGE,
    SEPARATE_GPU_ENCODE_COMPILE_MESSAGE,
    TAEHV_UNAVAILABLE_MESSAGE,
    WAN2PT2_ONLY_MESSAGE,
    VisionCodecOptions,
    configure_vision_codec,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _FakeWanModelWithoutCompile(torch.nn.Module):
    """What the codec reads from ``WanVAE_`` (``z_dim``, ``get_output_range``) -- without the decoder compile slot."""

    z_dim = 2

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def get_output_range(self) -> str:
        return "[-1,1]"


class _FakeWanModel(_FakeWanModelWithoutCompile):
    """... with the compile slot the original's active decoder exposed."""

    def enable_decoder_compile(self) -> None:
        self.calls.append("decoder_compile")


def _codec(*, compilable: bool = True) -> WanVideoCodec:
    model = _FakeWanModel() if compilable else _FakeWanModelWithoutCompile()
    codec = WanVideoCodec(model, mean=[0.0, 0.0], std=[1.0, 1.0], device="cpu", dtype=torch.float32)
    codec.encode_chunk_frames = {"256": 68, "480": 24, "720": 8}
    codec.encode_exact_durations = [17]
    return codec




def _released_source(source: str) -> str:
    """The module text a release export keeps: the internal-only marked regions dropped, markers inclusive."""
    begin, end = "COSMOS-RELEASE-" + "BEGIN-IGNORE", "COSMOS-RELEASE-" + "END-IGNORE"
    kept: list[str] = []
    inside = False
    for line in source.splitlines(keepends=True):
        if inside:
            inside = end not in line
        elif begin in line:
            inside = True
        else:
            kept.append(line)
    assert not inside
    return "".join(kept)


def test_a_distribution_without_the_taehv_decoder_refuses_the_flag_with_the_declared_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The TAEHV Super decoder modules are internal-only (runtime/manifests/tokenizer.py and wan_vae/taehv.py are not
    # exported); the export drops the marked load, and what remains refuses the flag instead of running the Wan decoder.
    released = _released_source(Path(vae_compile.__file__).read_text())
    assert "taehv_super_decoder" in released and "manifests.tokenizer " not in released
    module = types.ModuleType("vae_compile_released")
    monkeypatch.setitem(sys.modules, module.__name__, module)  # the dataclass resolves its annotations through it
    exec(compile(released, "vae_compile_released.py", "exec"), module.__dict__)
    codec = _codec()
    with pytest.raises(ValueError) as info:
        module.configure_vision_codec(
            codec,
            options=module.VisionCodecOptions(use_taehv_super_decoder=True, use_vae_decode_compile=True),
            output_dir=tmp_path,
            sample_resolution=None,
            sample_aspect_ratio=None,
            model_resolution="256",
        )
    assert str(info.value) == TAEHV_UNAVAILABLE_MESSAGE
    assert str(info.value) == (
        "--use-taehv-super-decoder is not available in this distribution: it does not include the TAEHV Super "
        "decoder. Run without the flag."
    )
    assert codec.active_decoder is codec.model and codec.model.calls == []  # refused before any compile




def test_the_separate_vae_gpu_flag_is_a_load_time_flag_that_excludes_the_encode_compile(tmp_path: Path) -> None:
    # RF-033-4 follow-up: the original's fourth flag (common/args.py:636) is active (bound at load) without compiling;
    # the original refused it together with the encode compile (inference.py:3011-3015), before any write.
    options = VisionCodecOptions(use_separate_pipeline_vision_decode_gpu=True)
    assert options.active and not options.compiles
    options.validate()
    VisionCodecOptions(use_vae_decode_compile=True, use_separate_pipeline_vision_decode_gpu=True).validate()
    with pytest.raises(ValueError) as refused:
        VisionCodecOptions(use_vae_encode_compile=True, use_separate_pipeline_vision_decode_gpu=True).validate()
    assert str(refused.value) == SEPARATE_GPU_ENCODE_COMPILE_MESSAGE
    assert str(refused.value) == (
        "--use-vae-encode-compile binds the compiled encoder to the weights on this rank's GPU, and "
        "--use-separate-pipeline-vision-decode-gpu moves the VAE to another one; use one or the other."
    )
    # The compile hook leaves the codec alone for the placement-only flag: the move is vae_placement's.
    codec = _codec()
    configure_vision_codec(
        codec,
        options=options,
        output_dir=tmp_path,
        sample_resolution=None,
        sample_aspect_ratio=None,
        model_resolution="256",
    )
    assert codec.model.calls == []


def test_flags_off_touch_nothing(tmp_path: Path) -> None:
    codec = _codec()
    configure_vision_codec(
        codec,
        options=VisionCodecOptions(),
        output_dir=tmp_path,
        sample_resolution=None,
        sample_aspect_ratio=None,
        model_resolution="256",
    )
    # Not even the tokenizer check runs for a non-Wan codec when nothing is requested (the original checked only
    # when a flag was set, inference.py:2980-2981).
    configure_vision_codec(
        SimpleNamespace(),
        options=VisionCodecOptions(),
        output_dir=None,
        sample_resolution=None,
        sample_aspect_ratio=None,
        model_resolution="256",
    )
    assert codec.model.calls == []


@pytest.mark.parametrize("options", [VisionCodecOptions(use_vae_decode_compile=True)])
def test_a_non_wan_codec_is_refused_with_the_original_text(tmp_path: Path, options: VisionCodecOptions) -> None:
    with pytest.raises(ValueError) as info:
        configure_vision_codec(
            SimpleNamespace(model=object()),
            options=options,
            output_dir=tmp_path,
            sample_resolution=None,
            sample_aspect_ratio=None,
            model_resolution="256",
        )
    assert str(info.value) == WAN2PT2_ONLY_MESSAGE


def test_decode_compile_enables_the_codec_models_static_compile(tmp_path: Path) -> None:
    codec = _codec()
    configure_vision_codec(
        codec,
        options=VisionCodecOptions(use_vae_decode_compile=True),
        output_dir=tmp_path,
        sample_resolution=None,
        sample_aspect_ratio=None,
        model_resolution="256",
    )
    assert codec.model.calls == ["decoder_compile"]
    with pytest.raises(ValueError) as info:
        configure_vision_codec(
            _codec(compilable=False),
            options=VisionCodecOptions(use_vae_decode_compile=True),
            output_dir=tmp_path,
            sample_resolution=None,
            sample_aspect_ratio=None,
            model_resolution="256",
        )
    assert str(info.value) == DECODE_COMPILE_UNSUPPORTED_MESSAGE


def _record_compile_encode(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from cosmos_framework.runtime.manifests import tokenizer_compile

    recorded: list[dict[str, Any]] = []

    def compile_encode(
        self: Any, warmup_resolutions: Any, output_dir: str, aspect_ratio: str | None = None, **kwargs: Any
    ) -> None:
        recorded.append(
            {
                "host_model": self.model.model,
                "host_scale": self.model.scale,
                "encode_chunk_frames": self.encode_chunk_frames,
                "encode_exact_durations": self.encode_exact_durations,
                "warmup_resolutions": list(warmup_resolutions),
                "output_dir": output_dir,
                "aspect_ratio": aspect_ratio,
                "is_driver": isinstance(self, tokenizer_compile.Wan2pt2Compile),
            }
        )

    monkeypatch.setattr(tokenizer_compile.Wan2pt2Compile, "compile_encode", compile_encode)
    return recorded


def test_encode_compile_runs_the_original_driver_through_the_codec_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = _record_compile_encode(monkeypatch)
    codec = _codec()
    configure_vision_codec(
        codec,
        options=VisionCodecOptions(use_vae_encode_compile=True),
        output_dir=tmp_path / "run",
        sample_resolution=None,
        sample_aspect_ratio=None,
        model_resolution="256",
    )
    (call,) = recorded
    # The host carries exactly what the original's interface offered the driver: the WanVAE_ itself, (mean, 1/std),
    # and the native chunk policy; the resolution falls back to the model's and the aspect ratio to "16,9" (:3008-3009).
    assert call["host_model"] is codec.model and call["is_driver"]
    assert call["host_scale"][0] is codec.scale_mean and call["host_scale"][1] is codec.scale_inv_std
    assert call["encode_chunk_frames"] == codec.encode_chunk_frames and call["encode_exact_durations"] == [17]
    assert call["warmup_resolutions"] == ["256"] and call["aspect_ratio"] == "16,9"
    assert call["output_dir"] == str(tmp_path / "run")
    assert codec.model.calls == []  # no decoder compile unless asked


def test_sample_overrides_select_the_compiled_resolution_and_aspect_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = _record_compile_encode(monkeypatch)
    codec = _codec()
    configure_vision_codec(
        codec,
        options=VisionCodecOptions(use_vae_decode_compile=True, use_vae_encode_compile=True),
        output_dir=tmp_path,
        sample_resolution="480",
        sample_aspect_ratio="4,3",
        model_resolution="256",
    )
    (call,) = recorded
    assert call["warmup_resolutions"] == ["480"] and call["aspect_ratio"] == "4,3"
    # The original's order: the decoder compile precedes the encoder compile (:3001 before :3017).
    assert codec.model.calls == ["decoder_compile"]


def test_encode_compile_without_any_resolution_is_refused_before_the_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The original always had model.config.resolution (:3008); the route's pipeline config carries a training
    # default instead, so a missing resolution is refused rather than compiled for an unknown size.
    recorded = _record_compile_encode(monkeypatch)
    with pytest.raises(ValueError) as refused:
        configure_vision_codec(
            _codec(),
            options=VisionCodecOptions(use_vae_encode_compile=True),
            output_dir=tmp_path,
            sample_resolution=None,
            sample_aspect_ratio=None,
            model_resolution=None,
        )
    assert str(refused.value) == ENCODE_COMPILE_RESOLUTION_MESSAGE and recorded == []


def test_encode_compile_needs_the_runs_output_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _record_compile_encode(monkeypatch)
    with pytest.raises(ValueError, match="output directory"):
        configure_vision_codec(
            _codec(),
            options=VisionCodecOptions(use_vae_encode_compile=True),
            output_dir=None,
            sample_resolution=None,
            sample_aspect_ratio=None,
            model_resolution="256",
        )


def test_default_aspect_ratio_matches_the_original_vision_size_default() -> None:
    assert vae_compile.DEFAULT_ASPECT_RATIO == "16,9"
