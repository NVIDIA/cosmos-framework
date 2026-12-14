# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.export.convert_model_to_diffusers.

The public repository documents python -m cosmos_framework.scripts.convert_model_to_diffusers; the implementation lives in
cosmos_framework.tools.export.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module("cosmos_framework.tools.export.convert_model_to_diffusers", run_name="__main__", alter_sys=True)
else:
    from cosmos_framework.tools.export.convert_model_to_diffusers import (
        _copy_bundled_lidar_vae,
        _refuse_existing_weights,
        _write_bimanual_transformer_metadata,
        main,
    )
    from cosmos_framework.tools.export.multiview_export import carry_exported_caption_metadata
    from cosmos_framework.tools.export.public_model_config import (
        build_public_export_model_config as _build_public_export_model_config,
    )

    __all__ = [
        "_build_public_export_model_config",
        "_carry_export_metadata",
        "_copy_bundled_lidar_vae",
        "_refuse_existing_weights",
        "_write_bimanual_transformer_metadata",
        "main",
    ]

    def _carry_export_metadata(source_config: dict, config_dict: dict) -> None:
        carry_exported_caption_metadata(config_dict, source_config)
