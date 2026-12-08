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

"""Convert a Hugging Face model to a DCP checkpoint."""

from cosmos_framework.runtime.launch.script_init import init_script

init_script(
    env={
        "COSMOS_DEVICE": "cpu",
    }
)

import math
from pathlib import Path
from typing import Annotated

import pydantic
import torch
import torch.distributed.checkpoint as dcp
import tyro
from torch.distributed.checkpoint.filesystem import FileSystemWriter

from cosmos_framework.checkpoint.dcp import CustomSavePlanner
from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.inference.loading.settings import published_inference_config
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.preprocessing.requests import (
    CheckpointOverrides,
    CheckpointType,
    ResolvedPath,
)
from cosmos_framework.tools.export import source_model


class Args(pydantic.BaseModel):
    checkpoint: CheckpointOverrides
    """Hugging Face checkpoint."""
    output_path: Annotated[ResolvedPath, tyro.conf.arg(aliases=("-o",))]
    """Output DCP checkpoint directory."""


def _is_diffusers_layout(path: Path) -> bool:
    """A published Diffusers snapshot carries per-component folders; a flat export of export_model does not."""
    return (path / "transformer" / "config.json").is_file() or (path / "model_index.json").is_file()


def convert_model_to_dcp(args: Args):
    print("Loading model...")
    checkpoint_config = args.checkpoint.build_checkpoint(checkpoints=OmniSetupOverrides.CHECKPOINTS)
    hf_path = checkpoint_config.download_checkpoint()
    # G2b (RF-032-4 section 41.4): the retired HF wrapper's two calls go through tools/export/source_model (the route's own
    # loader); legacy: Cosmos3OmniConfig(model=...), Cosmos3OmniModel.from_pretrained_dcp(hf_path, config=hf_config),
    # get_model_state_dict(hf_model.model).
    if checkpoint_config.checkpoint_type == CheckpointType.HF and _is_diffusers_layout(hf_path):
        # A local Hugging Face snapshot (downloaded by hand) has no catalog config file; its published root config.json
        # is the model document, exactly as the inference entry reads it for the same directory.
        hf_model_dict = published_inference_config(DiffusersSnapshot.from_pretrained(hf_path))["model"]
    else:
        # A flat export (model-*.safetensors + config.json, the documented `--config-file <dir>/config.json` route) and
        # the catalog entries carry their model document in the supplied config.
        hf_model_dict = checkpoint_config.load_model_config_dict()
    state_dict = source_model.load_source_state_dict(hf_path)

    # Match transformers default max shard size = 5GB.
    max_shard_size = 5 * 1024**3
    model_size = sum(p.numel() * p.element_size() for p in state_dict.values() if isinstance(p, torch.Tensor))
    thread_count = math.ceil(model_size / max_shard_size)

    print("Saving model...")
    storage_writer = FileSystemWriter(args.output_path / "model", thread_count=thread_count)
    dcp.save(state_dict=state_dict, storage_writer=storage_writer, planner=CustomSavePlanner())
    source_model.copy_source_checkpoint_json(hf_path, args.output_path)
    source_model.write_source_config(args.output_path / "model", hf_model_dict)  # legacy: hf_config.save_pretrained
    print(f"Saved checkpoint to {args.output_path}")


def main():
    args = tyro.cli(Args, description=__doc__, config=(tyro.conf.OmitArgPrefixes,))
    convert_model_to_dcp(args)


if __name__ == "__main__":
    main()
