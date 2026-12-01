#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# /// script
# requires-python = ">=3.11"
# dependencies = ["ngcsdk==5.1.10"]
# ///

"""Download one configuration's checkpoints from NGC and lay them out as a model workspace.

Run it with `uv run --script`; the model is public, so no NGC login is needed. The workspace is <root>/workspace/<type>-<variant>-<precision>,
printed relative to <root>. Mount <root> and set COSMOS3_MODEL__WORKSPACE to the mounted path of that
directory. Symlinks are relative, so the tree is valid at any mount path.
"""

import argparse
import contextlib
import os
import shutil
import sys
from pathlib import Path

# Load the dependency-free contract without importing the serving runtime.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cosmos3_serving/model"))

from profile_contract import MODEL_WORKSPACE, checkpoint_artifacts  # noqa: E402

NGC_MODEL = "nim/nvidia/cosmos3"


def download(version: str, root: Path) -> Path:
    """Return the downloaded artifact directory, fetching it first if it is missing."""
    downloads = root / "dl"
    final = downloads / f"{NGC_MODEL.rsplit('/', 1)[-1]}_v{version}"
    if final.exists():
        return final
    partial = downloads / ".partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries only the workspace path
        # Download as a guest: ngcsdk would log in with a key from the environment
        # and then require that key's own org.
        for name in ("NGC_API_KEY", "NGC_CLI_API_KEY"):
            os.environ.pop(name, None)
        from ngcsdk import Client

        client = Client()
        result = client.registry.model.download_version(f"{NGC_MODEL}:{version}", destination=str(partial))
    if result.status != "Completed":
        raise SystemExit(f"Download of {NGC_MODEL}:{version} ended as {result.status!r}")
    Path(result.path).rename(final)
    shutil.rmtree(partial)
    return final


def link(source: Path, destination: Path) -> None:
    os.symlink(os.path.relpath(source, destination.parent), destination)


def build_workspace(root: Path, name: str, artifacts: list[dict]) -> Path:
    workspace = root / "workspace" / name
    shutil.rmtree(workspace, ignore_errors=True)
    # Parents first: the model checkpoint root contains the nested guardrail paths.
    for artifact in sorted(artifacts, key=lambda a: len(Path(a["workspace_path"]).parts)):
        source = download(artifact["ngc_version"], root)
        target = workspace / artifact["workspace_path"]
        if target.parent.is_symlink():
            raise SystemExit(f"{artifact['workspace_path']} would be written through a symlink")
        target.parent.mkdir(parents=True, exist_ok=True)
        if artifact["workspace_path"] == MODEL_WORKSPACE:
            target.mkdir()
            for entry in source.iterdir():
                link(entry, target / entry.name)
        else:
            link(source, target)
    return workspace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-type", choices=("generator", "reasoner"), required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--precision", required=True)
    args = parser.parse_args()
    try:
        artifacts = checkpoint_artifacts(args.model_type, args.variant, args.precision)
    except KeyError:
        raise SystemExit(f"No {args.model_type} checkpoint for variant={args.variant} precision={args.precision}")
    root = args.root.resolve()
    name = f"{args.model_type}-{args.variant}-{args.precision}"
    print(build_workspace(root, name, artifacts).relative_to(root))


if __name__ == "__main__":
    main()
