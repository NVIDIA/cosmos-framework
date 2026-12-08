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

"""The original entry's vision-codec acceleration flags on the standalone route (RF-033-4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from cosmos_framework.inference.codecs.wan import WanVideoCodec

WAN2PT2_ONLY_MESSAGE = (
    "--use-taehv-super-decoder, --use-vae-decode-compile and --use-vae-encode-compile are currently "
    "integrated only with the Wan 2.2 4x16x16 vision tokenizer. Using them with another tokenizer "
    "requires a tokenizer-specific integration."
)
DECODE_COMPILE_UNSUPPORTED_MESSAGE = "--use-vae-decode-compile is unsupported by the active vision decoder."
TAEHV_UNAVAILABLE_MESSAGE = (
    "--use-taehv-super-decoder is not available in this distribution: it does not include the TAEHV Super decoder. "
    "Run without the flag."
)
SUPPLIED_PIPELINE_MESSAGE = (
    "--use-taehv-super-decoder, --use-vae-decode-compile, --use-vae-encode-compile and "
    "--use-separate-pipeline-vision-decode-gpu apply to the vision codec while the checkpoint is loaded; a supplied "
    "pipeline is used as is, so pass the flags without one."
)
DEFAULT_ASPECT_RATIO = "16,9"
SEPARATE_GPU_ENCODE_COMPILE_MESSAGE = (
    "--use-vae-encode-compile binds the compiled encoder to the weights on this rank's GPU, and "
    "--use-separate-pipeline-vision-decode-gpu moves the VAE to another one; use one or the other."
)
ENCODE_COMPILE_RESOLUTION_MESSAGE = (
    "--use-vae-encode-compile needs the resolution to compile the encoder for: a --resolution sample override or the "
    "loaded model configuration's resolution (model_resolution)."
)
RECONFIGURED_CODEC_MESSAGE = (
    "This Inferencer loaded its executor with different vision-codec compile settings; a loaded codec is not "
    "reconfigured in place -- use a new Inferencer for different --use-vae-decode-compile / --use-vae-encode-compile "
    "settings."
)


@dataclass(frozen=True)
class VisionCodecOptions:
    """The original's four vision-codec flags (``common/args.py:709-716``), all off by default."""

    use_vae_decode_compile: bool = False
    use_vae_encode_compile: bool = False
    use_taehv_super_decoder: bool = False
    use_separate_pipeline_vision_decode_gpu: bool = False

    @property
    def compiles(self) -> bool:
        return self.use_vae_decode_compile or self.use_vae_encode_compile

    @property
    def active(self) -> bool:
        return self.compiles or self.use_taehv_super_decoder or self.use_separate_pipeline_vision_decode_gpu

    def validate(self) -> None:
        """Refuse the original's encode-compile/separate-GPU exclusion."""
        if self.use_vae_encode_compile and self.use_separate_pipeline_vision_decode_gpu:
            raise ValueError(SEPARATE_GPU_ENCODE_COMPILE_MESSAGE)


def configure_vision_codec(
    codec: Any,
    *,
    options: VisionCodecOptions,
    output_dir: Path | None,
    sample_resolution: str | None,
    sample_aspect_ratio: str | None,
    model_resolution: str | None,
    bucket_name: str = "",
    object_store_credential_path_pretrained: str | None = "",
) -> None:
    """Apply the flags to the loaded codec in the original's order (``OmniInference._create``: the TAEHV decoder,
    the decoder compile, then the encoder compile); the bucket and credential are the tokenizer settings' own."""
    options.validate()
    if not (options.compiles or options.use_taehv_super_decoder):
        return
    if not isinstance(codec, WanVideoCodec):
        raise ValueError(WAN2PT2_ONLY_MESSAGE)
    if options.use_taehv_super_decoder:
        if codec.active_decoder is codec.model:
            raise ValueError(TAEHV_UNAVAILABLE_MESSAGE)
    if options.use_vae_decode_compile:
        enable_decoder_compile = getattr(codec.active_decoder, "enable_decoder_compile", None)
        if not callable(enable_decoder_compile):
            raise ValueError(DECODE_COMPILE_UNSUPPORTED_MESSAGE)
        enable_decoder_compile()
    if options.use_vae_encode_compile:
        resolution = sample_resolution or model_resolution
        if resolution is None:
            raise ValueError(ENCODE_COMPILE_RESOLUTION_MESSAGE)
        if output_dir is None:
            raise ValueError("--use-vae-encode-compile writes its AOT packages under the run's output directory")
        from cosmos_framework.runtime.manifests.tokenizer_compile import Wan2pt2Compile

        # legacy: projects/cosmos3/cosmos3/tokenizers/wan2pt2_vae_4x16x16.py:Wan2pt2VAEInterface.compile_encode
        host = Wan2pt2Compile()
        host.model = SimpleNamespace(model=codec.model, scale=(codec.scale_mean, codec.scale_inv_std))
        host.encode_chunk_frames = codec.encode_chunk_frames
        host.encode_exact_durations = codec.encode_exact_durations
        host.compile_encode(
            [resolution], output_dir=str(output_dir), aspect_ratio=sample_aspect_ratio or DEFAULT_ASPECT_RATIO
        )
