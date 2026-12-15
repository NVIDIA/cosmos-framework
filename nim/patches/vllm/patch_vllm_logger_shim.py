# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Install the legacy vLLM logger import used by the streaming API.

It imports ``RequestLogger`` from ``vllm.entrypoints.logger``. vLLM 0.24 relocated that
class to ``vllm.entrypoints.serve.utils.request_logger``. This patch writes a
small re-export module at the legacy path without duplicating upstream code.

The patch is idempotent, preserves a real upstream module if one exists, and
fails closed if neither the legacy nor relocated vLLM module is present.
"""

from importlib.util import find_spec
from pathlib import Path

# (legacy relative path, relocated relative path, import statement, exports)
SHIMS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "entrypoints/logger.py",
        "entrypoints/serve/utils/request_logger.py",
        "from vllm.entrypoints.serve.utils.request_logger import RequestLogger",
        ("RequestLogger",),
    ),
)

MARKER = "# Cosmos3 shim (patch_vllm_logger_shim.py)"


def _vllm_root() -> Path:
    spec = find_spec("vllm")
    locations = None if spec is None else spec.submodule_search_locations
    if not locations:
        raise RuntimeError("Installed vLLM package was not found")
    return Path(next(iter(locations)))


def render_shim(import_line: str, exports: tuple[str, ...]) -> str:
    exports_str = ", ".join(repr(export) for export in exports)
    return (
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"{MARKER}\n"
        "# Legacy import compatibility for code written against vLLM < 0.24.\n"
        f"{import_line}\n\n"
        f"__all__ = [{exports_str}]\n"
    )


def install_shims(vllm_root: Path) -> None:
    for legacy_rel, relocated_rel, import_line, exports in SHIMS:
        target = vllm_root / legacy_rel
        if target.exists():
            existing = target.read_text(encoding="utf-8")
            if MARKER in existing:
                print(f"[patch_vllm_logger_shim] already shimmed: {legacy_rel}")
            else:
                print(
                    "[patch_vllm_logger_shim] upstream still provides "
                    f"{legacy_rel}; preserving it"
                )
            continue

        relocated = vllm_root / relocated_rel
        if not relocated.is_file():
            raise RuntimeError(
                "[patch_vllm_logger_shim] expected vLLM relocated "
                f"module not found: {relocated}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_shim(import_line, exports), encoding="utf-8")
        print(f"[patch_vllm_logger_shim] installed shim: {legacy_rel}")


def main() -> None:
    install_shims(_vllm_root())


if __name__ == "__main__":
    main()
