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
applied so the diff and SHA-256 hashes match. The optional R3 snapshot patch in turn starts from
the routed-offload sources. Explicit requests require that layer. Automatic defaults use the
capability reported by the read-only check.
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

BASE = "vllm-0.30.0"
OFFLOAD = "vllm-0.30.0-routed-offload"
R3_SNAPSHOT = "vllm-0.30.0-r3-snapshot"
# vLLM PR #61161: https://github.com/vllm-project/vllm/commit/9edcc7fa7ec858e13d4dc10ed968b741e2c95d6a
# The 0.30 watermark fallback has no draft cache. Its draft draws already go through the shared Gumbel kernel.
# The verifier also backports NaN handling (#74588) and empty-residual recovery
# (#74688), and subtracts the prefix ratio before adding the residual in FP32.
# Upstream #60945 bounds adaptive lookahead and #66048 serializes count updates within one warp.
BLOCK_VERIFICATION = "vllm-0.30.0-block-verification"


def _chained_patched_hashes(files: Path, *stems: str) -> dict[str, set[str]]:
    """Accept a later hash at an earlier stage only along the exact per-file patch chain."""
    superseded: dict[str, set[str]] = {}
    latest: dict[str, str] = {}
    for stem in stems:
        manifest = json.loads((files / f"{stem}.json").read_text())
        for relative, hashes in manifest.items():
            if relative in latest:
                if hashes["original_sha256"] != latest[relative]:
                    raise RuntimeError(f"Broken vLLM patch chain for {relative} at {stem}")
                superseded.setdefault(relative, set()).add(hashes["patched_sha256"])
            elif stem == R3_SNAPSHOT:
                raise RuntimeError(f"R3 snapshot patch lacks a predecessor for {relative}")
            latest[relative] = hashes["patched_sha256"]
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


def _vllm_site() -> Path:
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin).parent.parent


def _block_verification_patch(site: Path, files: Path, *, check: bool, required: bool) -> None:
    if _apply_patch_set(site, files, BLOCK_VERIFICATION, check=check, allow_original=check):
        return
    if required:
        raise RuntimeError(f"Sampled block verification requires {BLOCK_VERIFICATION}. Rebuild the vLLM image.")
    logging.getLogger(__name__).warning(
        "vLLM image lacks the block verification fix. Rebuild before speculative sampling. "
        "Standard verification also needs the empty-residual fallback."
    )


def check_inprocess_block_verification() -> None:
    """In-process engines only need the sampler patch, not the agent serving extensions."""
    if importlib.metadata.version("vllm").split("+", 1)[0] == "0.30.0":
        _block_verification_patch(_vllm_site(), Path(__file__).parent, check=True, required=True)


def apply_patch(
    *,
    check: bool = False,
    require_routed_offload: bool = False,
    require_r3_snapshot: bool = False,
    require_block_verification: bool = False,
) -> bool:
    """Return whether the complete R3 snapshot layer is installed.

    Builds install and verify every layer. Read-only checks accept known older
    images unless a missing layer is required. Unknown or partial states raise.
    """
    if importlib.metadata.version("vllm") != "0.30.0":
        raise RuntimeError("Agent serving requires the qualified vllm==0.30.0 runtime")
    site = _vllm_site()
    files = Path(__file__).parent
    superseded = _chained_patched_hashes(files, BASE, OFFLOAD, R3_SNAPSHOT)
    _apply_patch_set(site, files, BASE, check=check, superseded=superseded)
    if not _apply_patch_set(site, files, "vllm-0.30.0-handoff", check=check, allow_original=check):
        logging.getLogger(__name__).warning(
            "vLLM image lacks the pinned handoff patch; using pageable buffer backups. "
            "Rebuild the runtime image to enable pinned backups."
        )
    offload = _apply_patch_set(
        site,
        files,
        OFFLOAD,
        check=check,
        allow_original=check,
        superseded=_chained_patched_hashes(files, OFFLOAD, R3_SNAPSHOT),
    )
    if not offload:
        if require_routed_offload:
            raise RuntimeError(f"vLLM image requires the {OFFLOAD} patch")
        logging.getLogger(__name__).warning(
            "vLLM image lacks the routed-experts offload patch; RoutedExpertsOffloadingConnector requires "
            "running patch_vllm without --check first."
        )
    # Base-only images lack the input files of the snapshot patch. Their hashes
    # have already been verified by the offload check above.
    snapshot = offload and _apply_patch_set(site, files, R3_SNAPSHOT, check=check, allow_original=check)
    if require_r3_snapshot and not snapshot:
        raise RuntimeError(f"R3 optimizations require {R3_SNAPSHOT}. Rebuild the vLLM runtime image.")
    _block_verification_patch(site, files, check=check, required=require_block_verification)
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate runtime compatibility without applying patches")
    parser.add_argument("--require-r3-snapshot", action="store_true", help="Require the R3 snapshot and NUMA hooks")
    parser.add_argument(
        "--require-block-verification", action="store_true", help="Require the speculative sampling fixes"
    )
    args = parser.parse_args()
    apply_patch(
        check=args.check,
        require_r3_snapshot=args.require_r3_snapshot,
        require_block_verification=args.require_block_verification,
    )


if __name__ == "__main__":
    main()
