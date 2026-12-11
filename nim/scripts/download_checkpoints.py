#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# /// script
# requires-python = ">=3.11"
# dependencies = ["ngcsdk==5.1.10", "pydantic>=2.10", "pydantic-settings>=2.2"]
# ///

"""Download one configuration's checkpoints from NGC and lay them out as a model workspace.

Run it with `uv run --script`; the model is public, so no NGC login is needed.
The command prints the version-specific workspace path relative to <root>. Mount <root>
and set COSMOS3_MODEL__WORKSPACE to the printed path under the mount.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos3_serving.model.checkpoints import prepare_workspace  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-type", choices=("generator", "reasoner"), required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--precision", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        workspace = prepare_workspace(root, args.model_type, args.variant, args.precision)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(workspace.relative_to(root))


if __name__ == "__main__":
    main()
