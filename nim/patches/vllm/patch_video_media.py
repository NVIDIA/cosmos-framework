# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Keep an FPS-only request from acquiring VideoMediaIO's implicit frame cap."""

from importlib.util import find_spec
from pathlib import Path
import py_compile


OLD_SIGNATURE = "        num_frames: int = 32,\n"
NEW_SIGNATURE = "        num_frames: int | None = None,\n"
OLD_ASSIGNMENT = "        self.num_frames = num_frames\n"
NEW_ASSIGNMENT = '''        # Cosmos3: an explicit FPS samples the full duration unless capped.
        self.num_frames = (
            num_frames if num_frames is not None
            else -1 if kwargs.get("fps") is not None else 32
        )
'''


def install_video_media(path: Path) -> None:
    text = path.read_text()
    if NEW_ASSIGNMENT in text and NEW_SIGNATURE in text:
        return
    if text.count(OLD_SIGNATURE) != 1 or text.count(OLD_ASSIGNMENT) != 1:
        raise RuntimeError(f"Unexpected vLLM VideoMediaIO source: {path}")
    text = text.replace(OLD_SIGNATURE, NEW_SIGNATURE).replace(OLD_ASSIGNMENT, NEW_ASSIGNMENT)
    compile(text, str(path), "exec")
    path.write_text(text)
    py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Installed vLLM package was not found")
    install_video_media(Path(next(iter(spec.submodule_search_locations))) / "multimodal/media/video.py")
