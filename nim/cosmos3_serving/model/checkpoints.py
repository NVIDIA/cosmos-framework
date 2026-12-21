# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare stock Cosmos3 checkpoints for offline use or server startup."""

import contextlib
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from cosmos3_serving.model.profile_contract import MODEL_WORKSPACE, checkpoint_artifacts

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
                from ngcsdk import Client

                print(f"Downloading {NGC_MODEL}:{version} to {downloads}", file=sys.stderr, flush=True)
                client = Client()
                client.configure(api_key="no-apikey", org_name="no-org", team_name="no-team")
                result = client.registry.model.download_version(f"{NGC_MODEL}:{version}", destination=staging)
            if result.status != "Completed":
                raise RuntimeError(f"Download of {NGC_MODEL}:{version} ended as {result.status!r}")
            Path(result.path).rename(final)
    return final


def build_workspace(root: Path, name: str, artifacts: list[dict]) -> Path:
    root = root.resolve()
    layout = [(artifact["workspace_path"], artifact["ngc_version"]) for artifact in artifacts]
    digest = hashlib.sha256(json.dumps(sorted(layout)).encode()).hexdigest()
    workspace = root / "workspace" / f"{name}-{digest}"
    # Check every download even on a restart so a missing version can be restored.
    links = {}
    for path, version in layout:
        source = download(version, root)
        target = Path(path)
        if target == Path(MODEL_WORKSPACE):
            links.update((target / entry.name, entry) for entry in source.iterdir())
        else:
            links[target] = source
    for target in links:
        if any(parent in links for parent in target.parents):
            raise RuntimeError(f"{target} would be written through a symlink")

    with publication_lock(workspace):
        if workspace.is_dir():
            return workspace
        with tempfile.TemporaryDirectory(dir=workspace.parent) as temp:
            tree = Path(temp) / "workspace"
            tree.mkdir()
            for relative, source in links.items():
                dest = tree / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(os.path.relpath(source, (workspace / relative).parent))
            tree.rename(workspace)
    return workspace


def prepare_workspace(root: Path, model_type: str, variant: str, precision: str) -> Path:
    try:
        artifacts = checkpoint_artifacts(model_type, variant, precision)
    except KeyError as exc:
        raise ValueError(f"No {model_type} checkpoint for variant={variant} precision={precision}") from exc
    return build_workspace(root, f"{model_type}-{variant}-{precision}", artifacts)
