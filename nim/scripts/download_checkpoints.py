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
import fcntl
import os
import sys
import tempfile
from pathlib import Path

# Load the dependency-free contract without importing the serving runtime.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cosmos3_serving/model"))

from profile_contract import MODEL_WORKSPACE, checkpoint_artifacts  # noqa: E402

NGC_MODEL = "nim/nvidia/cosmos3"


@contextlib.contextmanager
def publication_lock(path: Path):
    """Serialize writers for one cache entry. Keep the lock inode across runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def download(version: str, root: Path) -> Path:
    """Return a complete cached version, downloading it once across concurrent runs."""
    downloads = root / "dl"
    final = downloads / f"{NGC_MODEL.rsplit('/', 1)[-1]}_v{version}"
    if final.is_dir():
        return final
    with publication_lock(final):
        if final.is_dir():
            return final
        with tempfile.TemporaryDirectory(dir=downloads, prefix=".partial-") as staging:
            with contextlib.redirect_stdout(sys.stderr):  # stdout carries only the workspace path
                # A key would select its own org instead of the public guest model.
                for name in ("NGC_API_KEY", "NGC_CLI_API_KEY"):
                    os.environ.pop(name, None)
                from ngcsdk import Client

                result = Client().registry.model.download_version(f"{NGC_MODEL}:{version}", destination=staging)
            if result.status != "Completed":
                raise SystemExit(f"Download of {NGC_MODEL}:{version} ended as {result.status!r}")
            Path(result.path).rename(final)
    return final


def build_workspace(root: Path, name: str, artifacts: list[dict]) -> Path:
    root = root.resolve()
    workspace = root / "workspace" / name
    # Finish all downloads before changing an existing workspace. The main model
    # exposes its entries individually so the draft and guardrails can nest beside them.
    links = {}
    for artifact in artifacts:
        source = download(artifact["ngc_version"], root)
        target = Path(artifact["workspace_path"])
        if target == Path(MODEL_WORKSPACE):
            links.update((target / entry.name, entry) for entry in source.iterdir())
        else:
            links[target] = source
    for target in links:
        if any(parent in links for parent in target.parents):
            raise SystemExit(f"{target} would be written through a symlink")

    with publication_lock(workspace), tempfile.TemporaryDirectory(dir=workspace.parent) as temp:
        staging = Path(temp)
        fresh = not workspace.exists()
        tree = staging / "workspace" if fresh else workspace
        tree.mkdir(exist_ok=True)
        # Older workspaces are ordinary directories already mounted by servers.
        # Keep matching links in place and replace changed ones with a single rename.
        for relative, source in links.items():
            dest = tree / relative
            if dest.parent.resolve() != dest.parent.absolute():
                raise SystemExit(f"{relative} would be written through a symlink")
            dest.parent.mkdir(parents=True, exist_ok=True)
            value = os.path.relpath(source, (workspace / relative).parent)
            if dest.is_symlink() and os.readlink(dest) == value:
                continue
            pending = staging / ".pending-link"
            pending.symlink_to(value)
            pending.replace(dest)
        if fresh:
            tree.rename(workspace)
        else:
            # Drop obsolete checkpoint links when the selected artifact versions change.
            for old in workspace.rglob("*"):
                if old.is_symlink() and old.relative_to(workspace) not in links:
                    if old.resolve(strict=False).is_relative_to(root / "dl"):
                        old.unlink()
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
