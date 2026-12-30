# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Three fixes inside OmniGibson that the B1K backend needs on the unmodified upstream v3.9.3 image.

* ``__init__.py``: install the SIGINT handler only on the main thread (Ray actors import off it);
* ``omnigibson_5_1_0.kit``: disable ``omni.physx.supportui``, which conflicts with the image's Isaac Sim wheels;
* ``sensors/vision_sensor.py``: tolerate ``TypeError`` from ``annotator.detach`` while resizing a camera.

The patched files are byte-identical to the ones the r8–r10 collections ran. Stdlib only; for a read-only
container run ``python sim_patch.py`` at image build.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_COMMIT = "bd049de3119acdcdf2334fe9e1ebe060fa20c108"
IMAGE = (
    "nvcr.io/0970776711373753/cosmos3-behavior1k@sha256:"
    "2db5d0ff137ffa466746488b8f6eb4fb8b413922e2b496d189b1910d8e68582d"
)


@dataclass(frozen=True)
class FilePatch:
    path: str  # relative to the omnigibson package directory
    base_sha256: str
    sha256: str
    replacements: tuple[tuple[str, str, int], ...]  # (old, new, expected count)


_DETACH = "                annotator.detach([self._render_product.path])\n"
_DETACH_GUARDED = (
    "                try:\n"
    "                    annotator.detach([self._render_product.path])\n"
    "                except TypeError:\n"
    "                    # og3.9 port: detach can traverse an already-invalid synthetic-data node\n"
    "                    # (TypeError: Invalid NodeObj in getAttributes) when resizing before the graph\n"
    "                    # is fully materialized. The old render product is destroyed next anyway.\n"
    "                    pass\n"
)

PATCHES: tuple[FilePatch, ...] = (
    FilePatch(
        "__init__.py",
        "9d8900f6e35564909c71f1dd5a26e5686c82a17e861f03ceafa046980302c5ae",
        "ca6614566123fa2d5f64eba9cf3a76d0a246aff1772f15885eff0a9d04cf5ad3",
        (
            (
                "signal.signal(signal.SIGINT, shutdown_handler)\n",
                "# signal.signal() raises ValueError off the main thread (e.g. when omnigibson is imported inside a\n"
                "# Ray actor / worker thread), so only install the handler from the main thread.\n"
                "import threading as _threading  # noqa: E402\n"
                "\n"
                "if _threading.current_thread() is _threading.main_thread():\n"
                "    signal.signal(signal.SIGINT, shutdown_handler)\n",
                1,
            ),
        ),
    ),
    FilePatch(
        "omnigibson_5_1_0.kit",
        "a24b0a77969d54062382d51af806750f623f44025b8e9f8ed8b9aef010e92db1",
        "7712448aec4245c7c72c5e8a1a7b4df41f7a6e8016d6fa8b5c6ae13aca9fb37b",
        (
            (
                '"omni.physx.supportui" = {}\n',
                '#"omni.physx.supportui" = {}  # removed: pulls omni.physx 107.3.24 conflicting with'
                " isaacsim.exp.base=107.3.18\n",
                1,
            ),
        ),
    ),
    FilePatch(
        "sensors/vision_sensor.py",
        "329229d31461cca5992ca085f92d7bd3ec683845bc8a4f63b67cc84d873a7633",
        "7eff803779636a0c04f8352024712a505179535f76e793e57f078b845b2b97e8",
        ((_DETACH, _DETACH_GUARDED, 2),),
    ),
)


class SimPatchError(RuntimeError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _state(pkg: Path, patches: tuple[FilePatch, ...]) -> dict[str, str]:
    """``{path: "base" | "patched"}``; raises on a file that is neither."""
    out = {}
    for patch in patches:
        try:
            digest = _sha256((pkg / patch.path).read_bytes())
        except OSError as exc:
            raise SimPatchError(f"cannot read {pkg / patch.path}: {exc}; this backend runs on {IMAGE}") from exc
        if digest not in (patch.base_sha256, patch.sha256):
            raise SimPatchError(
                f"{pkg / patch.path} is neither the upstream nor the patched file; this backend runs on {IMAGE}"
            )
        out[patch.path] = "patched" if digest == patch.sha256 else "base"
    return out


def _write_atomic(target: Path, data: bytes) -> None:
    tmp = target.with_name(f".{target.name}.i4patch.{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.chmod(tmp, target.stat().st_mode & 0o7777)
        os.replace(tmp, target)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
    for pyc in (target.parent / "__pycache__").glob(f"{target.stem}.*.pyc"):
        pyc.unlink(missing_ok=True)


def ensure_patched(
    sim_root: Path | None = None, *, pkg: Path | None = None, patches: tuple[FilePatch, ...] = PATCHES
) -> dict[str, Any]:
    """Patch the sim tree if needed (under a lock; nothing is written unless every file checks out) and return
    the provenance stamp. Must run before ``import omnigibson``."""
    sim_root = Path(sim_root or os.environ.get("SIM_ROOT", "/opt/behavior1k"))
    try:
        commit = (sim_root / "SIM_COMMIT").read_text().strip()
    except OSError as exc:
        raise SimPatchError(f"cannot read {sim_root / 'SIM_COMMIT'}: {exc}; this backend runs on {IMAGE}") from exc
    if commit != BASE_COMMIT:
        raise SimPatchError(f"SIM_COMMIT is {commit}; this backend runs on upstream {BASE_COMMIT} ({IMAGE})")
    if pkg is None:
        spec = importlib.util.find_spec("omnigibson")  # locates the package without importing it
        if spec is None or spec.origin is None:
            raise SimPatchError("omnigibson is not installed in this interpreter")
        pkg = Path(spec.origin).parent
    if "base" in _state(pkg, patches).values():
        if "omnigibson" in sys.modules:
            raise SimPatchError("omnigibson was imported before the sim patch was applied")
        try:
            lock = open(pkg / ".i4-sim-patch.lock", "a")  # noqa: SIM115
        except OSError as exc:
            raise SimPatchError(f"the sim tree {pkg} is not writable ({exc}); run sim_patch.py at image build") from exc
        with lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pending = []
            for patch in patches:
                if _state(pkg, (patch,))[patch.path] == "base":
                    text = (pkg / patch.path).read_text()
                    for old, new, count in patch.replacements:
                        if text.count(old) != count:
                            raise SimPatchError(
                                f"{patch.path}: expected {count} occurrence(s) of {old!r}, found {text.count(old)}"
                            )
                        text = text.replace(old, new)
                    if _sha256(text.encode()) != patch.sha256:
                        raise SimPatchError(f"{patch.path}: the patched file does not hash to {patch.sha256}")
                    pending.append((pkg / patch.path, text.encode()))
            for target, data in pending:
                _write_atomic(target, data)
        if "base" in _state(pkg, patches).values():
            raise SimPatchError(f"{pkg}: the sim patch did not verify after writing")
    table = [BASE_COMMIT] + [[p.path, p.base_sha256, p.sha256] for p in patches]
    return {
        "sim_commit_image": commit,
        "sim_patch_sha256": _sha256(json.dumps(table, sort_keys=True).encode()),
        "sim_patch_files": {f"OmniGibson/omnigibson/{p.path}": p.sha256 for p in patches},
    }


if __name__ == "__main__":
    print(json.dumps(ensure_patched(), indent=2))
