# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""AVAE checkpoint restore: read the source checkpoint and load its generator state dict."""

import os
import shutil
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.checkpoint.replicated import load_on_rank_zero
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

# The checkpoint and config names the training configs read under the "AVAE" registry entry
# (``PRETRAINED_TOKENIZER_AVAE_48K_25HZ``).
AVAE_CHECKPOINT_NAME = "avae_48k_noncausal_25hz_64ch.ckpt"
AVAE_CONFIG_NAME = "avae_48k_noncausal_25hz_64ch.json"
_PUBLISHED_WEIGHTS_NAMES = ("diffusion_pytorch_model.safetensors", "model.safetensors")
_PUBLISHED_CONFIG_NAME = "config.json"


def materialize_source_avae_if_present(hf_path: Path, *, managed_snapshot: bool) -> None:
    """Materialize native AVAE ``.ckpt`` + ``.json`` in ``sound_tokenizer/`` when writable."""
    # Catalog downloads may be shared across users. Only augment an explicitly supplied local source.
    if managed_snapshot:
        return
    sound_dir = hf_path / "sound_tokenizer"
    if sound_dir.is_symlink() or not sound_dir.is_dir():
        return
    if (sound_dir / AVAE_CHECKPOINT_NAME).is_file() and (sound_dir / AVAE_CONFIG_NAME).is_file():
        return
    has_published = (sound_dir / _PUBLISHED_CONFIG_NAME).is_file() and any(
        (sound_dir / name).is_file() for name in _PUBLISHED_WEIGHTS_NAMES
    )
    if not has_published:
        return
    if not os.access(sound_dir, os.W_OK):
        print(f"Skipping AVAE materialization in read-only directory {sound_dir}")
        return
    materialize_avae_checkpoint(str(sound_dir))


def materialize_avae_checkpoint(local_dir: str) -> None:
    """Write the ``.ckpt`` + ``.json`` pair :func:`load_avae_checkpoint` reads next to a published ``sound_tokenizer/``.

    The public Hugging Face repositories ship the AVAE as ``sound_tokenizer/{config.json,
    diffusion_pytorch_model.safetensors}`` in the diffusers layout. The training loader reads a ``state_dict``
    checkpoint in the native ``nn.Sequential`` layout with ``strict=False``, so the published tensors are mapped back
    first; loading them as they are would match no decoder key and leave the decoder at its initial weights. A
    directory that already holds the pair is left alone, so the call is idempotent.
    """
    local = Path(local_dir)
    checkpoint_path = local / AVAE_CHECKPOINT_NAME
    config_path = local / AVAE_CONFIG_NAME
    if checkpoint_path.exists() and config_path.exists():
        return

    weights_path = next((local / name for name in _PUBLISHED_WEIGHTS_NAMES if (local / name).exists()), None)
    published_config_path = local / _PUBLISHED_CONFIG_NAME
    if weights_path is None or not published_config_path.exists():
        raise FileNotFoundError(
            f"The AVAE directory {local} holds neither {AVAE_CHECKPOINT_NAME} with {AVAE_CONFIG_NAME} nor the published "
            f"{_PUBLISHED_WEIGHTS_NAMES[0]} with {_PUBLISHED_CONFIG_NAME}."
        )

    from safetensors.torch import load_file

    from cosmos_framework.inference.codecs.avae import native_avae_state_dict

    # Each file is written under a process-specific name and renamed, so concurrent ranks never read a partial file.
    suffix = f".tmp-{os.getpid()}"
    if not checkpoint_path.exists():
        partial = checkpoint_path.with_name(checkpoint_path.name + suffix)
        torch.save({"state_dict": native_avae_state_dict(load_file(str(weights_path)))}, str(partial))
        os.replace(partial, checkpoint_path)
    if not config_path.exists():
        partial = config_path.with_name(config_path.name + suffix)
        shutil.copyfile(published_config_path, partial)
        os.replace(partial, config_path)


def load_avae_checkpoint(
    model: torch.nn.Module,
    pretrained_path: str | None,
    object_store_credential_path_pretrained: str,
    device: str,
) -> None:
    # Load checkpoint if provided
    if pretrained_path is not None and pretrained_path != "":

        def read_checkpoint() -> dict[str, Any]:
            if pretrained_path.startswith("s3://"):
                backend_args = {
                    "backend": "s3",
                    "s3_credential_path": object_store_credential_path_pretrained,
                    "path_mapping": None,
                }
                return easy_io.load(pretrained_path, backend_args=backend_args, map_location="cpu")
            else:
                return torch.load(pretrained_path, map_location="cpu")

        checkpoint = load_on_rank_zero(read_checkpoint) if TRAINING else read_checkpoint()

        # Determine the correct key for state dict
        if "generator" in checkpoint.keys():
            state_dict = checkpoint["generator"]
        elif "state_dict" in checkpoint.keys():
            state_dict = checkpoint["state_dict"]
        else:
            raise RuntimeError(f"No valid key found in checkpoint.keys(): {checkpoint.keys()}")

        # Load state dict (strict=False like original implementation)
        model.load_state_dict(state_dict, strict=False)
        log.debug(f"Loaded AVAE checkpoint from {pretrained_path}")
