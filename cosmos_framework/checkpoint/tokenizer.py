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

"""Stable Diffusion, Flux, Wan and DC-AE tokenizer checkpoint loading."""

from pathlib import Path
from typing import Any

import safetensors.torch
import torch

from cosmos_framework.configs.core.flags import INTERNAL, TRAINING
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log


def load_stable_diffusion_vae(self, vae_path: str, subfolder: str | None) -> torch.nn.Module:
    """Load a diffusers AutoencoderKL model."""
    try:
        from diffusers import AutoencoderKL
    except ImportError as error:
        raise ImportError(
            "StableDiffusionVAEInterface requires diffusers. Install diffusers or use wan2pt1_tokenizer."
        ) from error

    kwargs: dict[str, object] = {"torch_dtype": self._dtype}
    if subfolder is not None:
        kwargs["subfolder"] = subfolder
    if vae_path.startswith("s3://"):
        raise ValueError(
            "StableDiffusionVAEInterface expects a Hugging Face repo id or local diffusers VAE directory, "
            f"not an S3 path: {vae_path}"
        )
    return AutoencoderKL.from_pretrained(vae_path, **kwargs)


def print_load_warning(missing: list[str], unexpected: list[str]) -> None:
    if len(missing) > 0 and len(unexpected) > 0:
        print(f"Got {len(missing)} missing keys:\n\t" + "\n\t".join(missing))
        print("\n" + "-" * 79 + "\n")
        print(f"Got {len(unexpected)} unexpected keys:\n\t" + "\n\t".join(unexpected))
    elif len(missing) > 0:
        print(f"Got {len(missing)} missing keys:\n\t" + "\n\t".join(missing))
    elif len(unexpected) > 0:
        print(f"Got {len(unexpected)} unexpected keys:\n\t" + "\n\t".join(unexpected))


def load_flux_ae_checkpoint(ae: torch.nn.Module, local_path: str | None, backend_args: dict[str, Any] | None) -> None:
    if local_path is not None and local_path != "":
        # We use safetensors.torch.load_file to load the checkpoint from Hugging Face.
        # For Cosmos checkpoints, they are stored as distributed checkpoints.
        # Handle S3 paths using easy_io
        if local_path.startswith("s3://"):
            byte_stream = easy_io.load(local_path, backend_args=backend_args, file_format="byte")
            sd = safetensors.torch.load(byte_stream)
        else:
            sd = safetensors.torch.load_file(local_path)
        missing, unexpected = ae.load_state_dict(sd, strict=False, assign=True)
        print_load_warning(missing, unexpected)


def load_wan2pt1_checkpoint(
    model: torch.nn.Module,
    pretrained_path: str,
    object_store_credential_path_pretrained: str,
    device: str | torch.device,
) -> None:
    if pretrained_path.startswith("s3://"):
        backend_args = {
            "backend": "s3",
            "s3_credential_path": object_store_credential_path_pretrained,
        }
    else:
        backend_args = None

    ckpt = easy_io.load(
        pretrained_path,
        backend_args=backend_args,
        map_location=device,
    )

    # load checkpoint
    log.info(f"loading {pretrained_path}")
    model.load_state_dict(ckpt, assign=True)


def load_wan2pt2_checkpoint(
    model: torch.nn.Module,
    pretrained_path: str,
    object_store_credential_path_pretrained: str,
    device: str | torch.device,
) -> None:
    if pretrained_path.startswith("hf://"):
        # easy_io has no 'hf' backend, so an hf:// URI must be resolved to a
        # local file first. Do this regardless of INTERNAL (unlike s3:// paths,
        # which are loaded directly from the object store in INTERNAL mode) so
        # that HF-only checkpoints (e.g. Cosmos3-Edge) work without setting
        # COSMOS_INTERNAL=0.
        from cosmos_framework.checkpoint.loading import _download_hf_checkpoint

        pretrained_path = _download_hf_checkpoint(pretrained_path)
    elif not INTERNAL:
        from cosmos_framework.checkpoint.loading import download_checkpoint_v2

        pretrained_path = download_checkpoint_v2(pretrained_path)
    if pretrained_path.startswith("s3://"):
        backend_args = {
            "backend": "s3",
            "s3_credential_path": object_store_credential_path_pretrained,
        }
    else:
        backend_args = None

    ckpt = easy_io.load(
        pretrained_path,
        backend_args=backend_args,
        map_location=device,
    )

    # load checkpoint
    log.info(f"loading {pretrained_path}")
    model.load_state_dict(ckpt, assign=TRAINING)


@staticmethod
def load_taehv_checkpoint(checkpoint_path: str | Path, credential_path: str) -> dict[str, torch.Tensor]:
    """Load an upstream TAEHV Super state dict: an object-store or local ``.pth``, or a local ``.safetensors``."""
    checkpoint_path = str(checkpoint_path)
    if checkpoint_path.startswith("s3://"):
        checkpoint = easy_io.load(
            checkpoint_path,
            backend_args={"backend": "s3", "s3_credential_path": credential_path},
            map_location="cpu",
            weights_only=True,
        )
    elif checkpoint_path.endswith(".safetensors"):
        checkpoint = safetensors.torch.load_file(checkpoint_path, device="cpu")
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if type(checkpoint) is not dict or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in checkpoint.items()
    ):
        raise ValueError(f"TAEHV checkpoint has an invalid state-dict format: {checkpoint_path}")
    return checkpoint


def restore_taehv_decoder(
    self: torch.nn.Module,
    checkpoint_path: str | Path,
    object_store_credential_path_pretrained: str,
) -> None:
    checkpoint = self._load_checkpoint(checkpoint_path, object_store_credential_path_pretrained)
    decoder_state = {
        key.removeprefix("decoder."): value for key, value in checkpoint.items() if key.startswith("decoder.")
    }
    self.decoder.load_state_dict(decoder_state, strict=True)


def load_dcae_model(self):
    if self.cfg.pretrained_source == "dc-ae-v-fsdp":
        checkpoint = torch.load(self.cfg.pretrained_path, map_location="cpu", weights_only=True)
        if self.cfg.pretrained_ema and "ema_model_state_dict" in checkpoint:
            state_dict = checkpoint["ema_model_state_dict"]
            state_dict = state_dict[list(state_dict)[0]]
        else:
            state_dict = checkpoint["model_state_dict"]
        self.load_state_dict(state_dict)
    else:
        raise NotImplementedError


def load_dcae4x32x32_checkpoint(
    self,
    checkpoint_path: str | None,
    bucket_name: str,
    vae_path: str,
    object_store_credential_path_pretrained: str,
    device: str,
) -> None:
    checkpoint_source = checkpoint_path or f"s3://{bucket_name}/{vae_path}"
    if checkpoint_path is not None:
        checkpoint = easy_io.load(checkpoint_path, map_location=device)
    else:
        backend_args = {
            "backend": "s3",
            "s3_credential_path": object_store_credential_path_pretrained,
        }
        checkpoint = easy_io.load(checkpoint_source, backend_args=backend_args, map_location=device)
    log.info(f"loading {checkpoint_source}")

    self.model.load_state_dict(checkpoint["model_state_dict"], assign=True)
