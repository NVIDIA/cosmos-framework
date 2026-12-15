# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Install the Cosmos3 NVDEC backend beside upstream vLLM 0.24 video.py.

vLLM 0.24 owns model-specific video backends and a processor-to-backend
registry in ``vllm.multimodal.video``. Replacing that file would remove the
Qwen3-VL sampling behavior needed by the Cosmos3 reasoner, so this patch copies
``pynvvc_backend.py`` beside it and appends one registration import instead.

The patch is idempotent and deliberately fails closed when the installed vLLM
layout no longer matches the expected 0.24 contract.
"""

from importlib.util import find_spec
from pathlib import Path
import shutil

MARKER = "# Cosmos3: register PyNVVideoBackend (pynvvc)"
IMPORT_LINE = (
    "\n\n"
    + MARKER
    + "\n"
    + "from .pynvvc_backend import PyNVVideoBackend  # noqa: F401,E402\n"
)


def _vllm_multimodal_root() -> Path:
    spec = find_spec("vllm")
    locations = None if spec is None else spec.submodule_search_locations
    if not locations:
        raise RuntimeError("Installed vLLM package was not found")
    return Path(next(iter(locations))) / "multimodal"


def install_video_backend(vllm_multimodal: Path, source_module: Path) -> None:
    video_py = vllm_multimodal / "video.py"
    destination_module = vllm_multimodal / "pynvvc_backend.py"

    if not video_py.is_file():
        raise RuntimeError(f"[patch_video] target not found: {video_py}")
    if not source_module.is_file():
        raise RuntimeError(f"[patch_video] sidecar source not found: {source_module}")

    text = video_py.read_text(encoding="utf-8")
    if "VIDEO_LOADER_REGISTRY" not in text:
        raise RuntimeError(
            "[patch_video] expected vLLM VIDEO_LOADER_REGISTRY "
            f"contract was not found in {video_py}"
        )

    # Always refresh the sidecar so rebuilds pick up local implementation
    # changes, even when the registration import was installed previously.
    shutil.copy2(source_module, destination_module)
    print(f"[patch_video] installed sidecar: {destination_module}")

    if MARKER in text:
        print("[patch_video] video.py already patched, skipping registration")
        return

    video_py.write_text(text.rstrip() + IMPORT_LINE, encoding="utf-8")
    print("[patch_video] registered PyNVVideoBackend from the sidecar module")


def main() -> None:
    install_video_backend(
        _vllm_multimodal_root(),
        Path(__file__).with_name("pynvvc_backend.py"),
    )


if __name__ == "__main__":
    main()
