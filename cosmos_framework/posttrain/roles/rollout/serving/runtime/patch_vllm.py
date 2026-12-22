# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Build all reviewed vLLM 0.30.0 patches or validate runtime compatibility.

The extension reuses vLLM's official renderer, AsyncLLM and detokenizer and adds text deltas, raw
generated-token logprobs, complete media masks, per-item ``semantic_sha256`` media identity, worker
identity, timestamps and cancellation to the scale-out server, keeps a finished generation's routed experts
when a lagging stream merges its outputs, and stamps every generated token with the weight version of the
scheduler step that sampled it (``weight_version_spans``). Its identity route returns
``serving.identity.engine_identity`` (extension ``agent-token-trace-v5``); the Proxy checks it on every
engine before accepting sessions. Every target file must match its original or patched SHA-256 in ``vllm-0.30.0.json``, so
unknown sources and partially applied serving patches are rejected. The separate ``vllm-0.30.0-handoff``
and ``vllm-0.30.0-routed-offload`` patches pin large CUDA buffer backups during level-2 sleep and wire
scheduler routed-expert slots plus external cache resets into KV offloading. Existing images with only the
base serving patch remain compatible with ``--check`` and can be upgraded incrementally. Builds always apply
and verify every patch; ``--check`` only validates runtime compatibility without modifying installed sources.

If ``vllm-0.30.0.diff`` changes ``vllm/v1/core/sched/scheduler.py`` or ``vllm/v1/engine/core.py``,
regenerate ``vllm-0.30.0-routed-offload.{diff,json}`` from the sources with the updated base patch
applied so the diff and SHA-256 hashes match.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import subprocess
from pathlib import Path

OPTIONAL_PATCHES = ("vllm-0.30.0-handoff", "vllm-0.30.0-routed-offload")


def _chained_patched_hashes(files: Path, base_manifest: dict[str, dict[str, str]]) -> dict[str, set[str]]:
    """Return downstream patched SHA-256s for files that optional patches upgrade on top of ``vllm-0.30.0``."""
    superseded: dict[str, set[str]] = {}
    for stem in OPTIONAL_PATCHES:
        path = files / f"{stem}.json"
        if not path.is_file():
            continue
        downstream = json.loads(path.read_text())
        for relative, hashes in downstream.items():
            base = base_manifest.get(relative)
            if base is not None and hashes["original_sha256"] == base["patched_sha256"]:
                superseded.setdefault(relative, set()).add(hashes["patched_sha256"])
    return superseded


def _apply_patch_set(
    site: Path,
    files: Path,
    name: str,
    *,
    check: bool,
    allow_original: bool = False,
    superseded: dict[str, set[str]] | None = None,
) -> bool:
    manifest = json.loads((files / f"{name}.json").read_text())
    states = set()
    for relative, hashes in manifest.items():
        actual = hashlib.sha256((site / relative).read_bytes()).hexdigest()
        if actual == hashes["patched_sha256"] or (superseded is not None and actual in superseded.get(relative, ())):
            states.add("patched")
        elif actual == hashes["original_sha256"]:
            states.add("original")
        else:
            raise RuntimeError(f"Unrecognized vLLM source; refusing to patch {relative}: {actual}")
    if states == {"patched"}:
        return True
    if allow_original and states == {"original"}:
        return False
    if check or states != {"original"}:
        raise RuntimeError(f"Incomplete agent serving extension: {sorted(states)}")
    command = ["patch", "--batch", "--forward", "-p1", "-i", str(files / f"{name}.diff")]
    subprocess.run([*command, "--dry-run"], cwd=site, check=True)
    subprocess.run(command, cwd=site, check=True)
    return _apply_patch_set(site, files, name, check=True, superseded=superseded)


def apply_patch(*, check: bool = False) -> None:
    """Install and verify all patches, or check the supported runtime states without writing."""
    if importlib.metadata.version("vllm") != "0.30.0":
        raise RuntimeError("Agent serving requires the qualified vllm==0.30.0 runtime")
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.origin is not None
    site = Path(spec.origin).parent.parent
    files = Path(__file__).parent
    base_manifest = json.loads((files / "vllm-0.30.0.json").read_text())
    superseded = _chained_patched_hashes(files, base_manifest)
    _apply_patch_set(site, files, "vllm-0.30.0", check=check, superseded=superseded)
    if not _apply_patch_set(site, files, "vllm-0.30.0-handoff", check=check, allow_original=check):
        logging.getLogger(__name__).warning(
            "vLLM image lacks the pinned handoff patch; using pageable buffer backups. "
            "Rebuild the runtime image to enable pinned backups."
        )
    if not _apply_patch_set(site, files, "vllm-0.30.0-routed-offload", check=check, allow_original=check):
        logging.getLogger(__name__).warning(
            "vLLM image lacks the routed-experts offload patch; RoutedExpertsOffloadingConnector requires "
            "running patch_vllm without --check first."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate runtime compatibility without applying patches")
    args = parser.parse_args()
    apply_patch(check=args.check)


if __name__ == "__main__":
    main()
