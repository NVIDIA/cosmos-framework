# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Online Signed-RF on the shared colocated rollout/reward/trainer/checkpoint runner of DiffusionNFT.

Set ``SIGNED_RF_CONFIG`` to your own importable Python recipe path relative to the repository root.
It must configure SignedRFConfig, the source data, base checkpoint and reward provider.
Check the manifest without GPUs before removing ``--validate-manifest`` to train::

    PYTHONPATH=. python -m cosmos_framework.posttrain.entrypoints.signed_rf \
      --config "$SIGNED_RF_CONFIG" --validate-manifest
"""

from __future__ import annotations

from cosmos_framework.posttrain.entrypoints.nft import _validate_and_exit, run
from cosmos_framework.posttrain.utils.entry import cli, out_dir


def main() -> None:
    config_path, opts, validate = cli(
        "Cosmos3 colocated online Signed-RF",
        default_config="cosmos_framework/posttrain/config/config_signed_rf.py",
    )
    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.config.signed_rf import SignedRFConfig

    config = load_config(config_path, ["--", *opts])
    if str(config.algorithm) != "signed_rf" or not isinstance(instantiate(config.rl), SignedRFConfig):
        raise ValueError("the Signed-RF entrypoint requires algorithm=signed_rf and a SignedRFConfig at config.rl")
    if validate:
        _validate_and_exit(config)
    run(config, config_path, opts, out_dir(config))


if __name__ == "__main__":
    main()
