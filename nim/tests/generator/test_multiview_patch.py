# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import ast
import inspect
import subprocess
import sys
from pathlib import Path

from cosmos3_serving.generator import media

PATCH = Path(__file__).resolve().parents[2] / "patches/vllm-omni/multiview-av-cosmos3-integration.patch"


def _added_source() -> str:
    lines = PATCH.read_text().splitlines()
    return "\n".join(
        line[1:] for line in lines if line.startswith("+") and not line.startswith("+++")
    )


def _decode_calls(source: str) -> list[ast.Call]:
    calls = []
    start = source.find("decode_video_frames(")
    while start != -1:
        depth = 0
        for end in range(source.index("(", start), len(source)):
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            if depth == 0:
                break
        calls.append(ast.parse(source[start:end + 1], mode="eval").body)
        start = source.find("decode_video_frames(", end)
    return calls


def test_patch_decodes_through_the_runtime_media_signature():
    added = _added_source()
    assert "from cosmos3_serving.generator.media import decode_video_frames" in added
    assert "imageio" not in added
    signature = inspect.signature(media.decode_video_frames)
    calls = _decode_calls(added)
    assert len(calls) == 2
    for call in calls:
        signature.bind(*call.args, **{keyword.arg: None for keyword in call.keywords})


def test_engine_worker_can_import_what_the_patch_uses():
    code = (
        "from cosmos3_serving.generator.media import decode_video_frames; "
        "from cosmos3_serving.generator.schemas.multiview import MULTIVIEW_MAX_NUM_FRAMES; "
        "assert isinstance(MULTIVIEW_MAX_NUM_FRAMES, int)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
