# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare the public Cosmos3-Nano-Transfer-Auto daytime scene for serving."""

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from examples.common import ExampleRequestError


REVISION = "29c7f8ca0ee0c22b94dfadaae56f3ea8ee46d409"
SOURCE = f"https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto/resolve/{REVISION}/assets/sample_data"
CHECKSUMS = Path(__file__).parent / "assets" / "multiview" / "SHA256SUMS"


def _fetch(root: Path, name: str, checksums: dict[str, str]) -> Path:
    expected = checksums[name]
    path = root / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        part = Path(staging) / "download"
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        if hashlib.sha256(part.read_bytes()).hexdigest() != expected:
            raise ExampleRequestError(f"Public sample checksum mismatch for {name}")
        part.replace(path)
    return path


def _lidar_control(archive: Path) -> Path:
    """Convert the public 100-sweep sparse HD map to the serving API's metric tensor."""
    import numpy as np
    from safetensors.numpy import save_file

    target = archive.with_name("control-128x1800-v1.safetensors")
    if target.is_file():
        return target
    frames = np.zeros((3, 100, 128, 1800), dtype=np.float32)
    with tarfile.open(archive) as tar:
        for sweep in range(frames.shape[1]):
            prefix = f"daytime_scene.{sweep * 3:06d}.lidar_"
            arrays = {}
            for field in ("row", "col", "range"):
                with tar.extractfile(f"{prefix}{field}.npz") as member:
                    with np.load(io.BytesIO(member.read()), allow_pickle=False) as data:
                        arrays[field] = data[data.files[0]]
            # Match Framework's nearest nonzero return across each pair of native columns.
            native = np.zeros((128, 3600), dtype=np.float32)
            native[arrays["row"], arrays["col"]] = arrays["range"]
            native[native == 0] = np.inf
            nearest = native.reshape(128, 1800, 2).min(axis=2)
            valid = np.isfinite(nearest) & (nearest > 0)
            frames[0, sweep] = np.where(valid, nearest, 0)
            frames[1, sweep] = valid  # Occupied HD-map rays have unit intensity.
            frames[2, sweep] = valid
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        part = Path(staging) / target.name
        save_file({"frames": frames}, part)
        part.replace(target)
    return target


def daytime_manifest(*, include_lidar: bool) -> tuple[Path, dict]:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    root = cache / "cosmos3" / "multiview" / REVISION
    entries = (line.split() for line in CHECKSUMS.read_text().splitlines())
    checksums = {name: digest for digest, name in entries}
    source = json.loads(_fetch(root, "input-transfer-auto.jsonl", checksums).read_text())
    views = []
    for view in source["multiview"]["views"]:
        _fetch(root, view["control_path"], checksums)
        caption = json.loads(_fetch(root, view["caption_path"], checksums).read_text())
        views.append({
            "camera_key": view["camera_key"],
            "control_path": view["control_path"],
            "prompt": caption["caption_structured"]["chunk_0_300"]["caption"],
        })
    negative = _fetch(root, "daytime_scene/captions/negative_prompt.txt", checksums)
    request = {
        "model_mode": "text2video",
        "resolution": "480_16_9",
        "seed": source["seed"],
        "guidance_scale": source["guidance"],
        "num_inference_steps": source["num_steps"],
        "flow_shift": source["shift"],
        "multiview": {"views": views, "per_view_negative_prompt": negative.read_text().strip()},
    }
    if include_lidar:
        archive = _fetch(root, source["lidar"]["control_path"], checksums)
        request["lidar"] = {"control_path": str(_lidar_control(archive).resolve())}
    return root, request
