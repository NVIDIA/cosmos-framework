# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Create three synthetic run directories for a CPU-only resume check.

Needs PyAV and NumPy, which come with the application package's base dependencies. Install them first
and run this script from ``assets/failuregen/`` as README.md in this directory shows: ``uv sync``, then
``uv run python ../smoke/resume/make_fixture.py <new directory>``.
"""

import argparse
from pathlib import Path

import av
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for disposable run copies")
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    for name in ("valid", "empty", "truncated"):
        run = root / name
        run.mkdir()
        (run / ".complete").touch()

    video = root / "valid/synth.mp4"
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("libx264", rate=5)
        stream.width = stream.height = 960
        stream.pix_fmt = "yuv420p"
        for index in range(17):
            pixels = np.full((960, 960, 3), 12 * index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    (root / "empty/synth.mp4").touch()
    (root / "truncated/synth.mp4").write_bytes(video.read_bytes()[:64])


if __name__ == "__main__":
    main()
