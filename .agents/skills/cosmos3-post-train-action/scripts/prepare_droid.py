#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Create a local synthetic LeRobot v3 fixture for the DROID training launchers.

Each clip shows a gripper transporting a block along an arc. One joint moves
while the other six stay fixed. Three views, poses and actions share the same
trajectory. These illustrative coordinates are unsuitable for robot control.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SOURCE = Path(__file__).resolve().parents[1] / "assets/droid-trajectories.json"
DATASET = "droid_plus_lerobot_640x360_20260412"
CAMERAS = ("wrist_image", "exterior_image_1", "exterior_image_2")
HEIGHT, WIDTH = 360, 640


def draw_views(angle: float, goal: float, closed: bool) -> list[np.ndarray]:
    def pixel(yaw: float) -> int:
        return round(WIDTH / 2 + 580 * np.sin(yaw))

    x, target = pixel(angle), pixel(goal)
    y = round(209 + 175 * (1 - np.cos(angle)))
    view = np.full((HEIGHT, WIDTH, 3), (36, 48, 66), np.uint8)
    view[202:] = (91, 100, 108)
    view[246:260, target - 38 : target + 38] = (92, 235, 122)
    view[y - 22 : y + 22, x - 22 : x + 22] = (226, 108, 45)
    view[: y - 26, x - 8 : x + 8] = (180, 184, 196)
    view[y - 34 : y - 24, x - 45 : x + 45] = (190, 210, 220)
    opening = 23 if closed else 37
    for offset in (-opening - 8, opening):
        view[y - 31 : y + 8, x + offset : x + offset + 8] = (186, 190, 212)
    # Center the wrist view on the block, with neutral padding at the boundary.
    wrist = np.full_like(view, (36, 48, 66))
    offset = WIDTH // 2 - x
    start, stop = max(0, offset), min(WIDTH, WIDTH + offset)
    wrist[:, start:stop] = view[:, start - offset : stop - offset]
    return [wrist, view, view[:, ::-1].copy()]


def build_split(root: Path, spec: dict) -> dict:
    camera_keys = [f"observation.image.{name}_left" for name in CAMERAS]
    joint_names = [f"joint_{i}" for i in range(7)]
    poses = ["x", "y", "z", "roll", "pitch", "yaw"]
    fields = {
        "observation.state.cartesian_position": poses,
        "observation.state.joint_positions": joint_names,
        "observation.state.gripper_position": ["gripper"],
        "action.joint_position": joint_names,
        "action.gripper_position": ["gripper"],
    }
    features = {
        **{
            k: {
                "dtype": "video",
                "shape": (HEIGHT, WIDTH, 3),
                "names": ["height", "width", "channels"],
            }
            for k in camera_keys
        },
        **{
            k: {"dtype": "float32", "shape": (len(names),), "names": names}
            for k, names in fields.items()
        },
    }
    dataset = LeRobotDataset.create(
        repo_id="local",
        root=root,
        features=features,
        fps=spec["fps"],
        robot_type="synthetic",
        vcodec="h264",
    )
    n = spec["frames"]
    try:
        for episode in spec[root.name]:
            angles = np.linspace(episode["start_rad"], episode["end_rad"], n)
            for i, angle in enumerate(angles):
                next_angle = angles[min(i + 1, n - 1)]
                r = spec["radius_m"]
                pose = [
                    r * np.cos(angle),
                    r * np.sin(angle),
                    spec["height_m"],
                    np.pi,
                    0,
                    angle,
                ]
                views = draw_views(angle, episode["goal_rad"], closed=i < n - 1)
                dataset.add_frame(
                    {
                        **dict(zip(camera_keys, views, strict=True)),
                        "observation.state.cartesian_position": np.array(
                            pose, np.float32
                        ),
                        "observation.state.joint_positions": np.array(
                            [angle, *spec["fixed_joints_rad"]], np.float32
                        ),
                        "observation.state.gripper_position": np.array(
                            [0.75 if i < n - 1 else 0.05], np.float32
                        ),
                        "action.joint_position": np.array(
                            [next_angle, *spec["fixed_joints_rad"]], np.float32
                        ),
                        "action.gripper_position": np.array(
                            [0.75 if i < n - 2 else 0.05], np.float32
                        ),
                        "task": spec["task"],
                    }
                )
            dataset.save_episode(parallel_encoding=False)
    finally:
        dataset.finalize()

    # The DROID policy's keep-ranges filter keys episodes by a dataset-specific
    # string. Add it to the new local episode metadata before the first read.
    ranges = {}
    for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path)
        ids = [
            f"synthetic/{root.name}/{i:03d}" for i in table["episode_index"].to_pylist()
        ]
        pq.write_table(table.append_column("episode_id", pa.array(ids)), path)
        ranges.update({key: [[0, n]] for key in ids})
    if len(ranges) != len(spec[root.name]):
        raise ValueError(f"Unexpected episode count in {root}")
    return ranges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for generated training data",
    )
    args = parser.parse_args()
    source_bytes = SOURCE.read_bytes()
    spec = json.loads(source_bytes)
    output = args.output.resolve()
    if args.output.is_symlink() or output.exists():
        raise FileExistsError(
            f"Choose a new output path. Refusing to reuse {args.output}"
        )
    output.mkdir(parents=True)
    root = output / DATASET
    success = build_split(root / "success", spec)
    failure = build_split(root / "failure", spec)
    (output / "droid-ranges.json").write_text(json.dumps(success, indent=2) + "\n")
    meta = {
        "synthetic": True,
        "input_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "dataset": root.name,
        "policy_filter": "droid-ranges.json",
        "fps": spec["fps"],
        "frames_per_episode": spec["frames"],
        "success_episodes": len(success),
        "failure_episodes": len(failure),
        "cameras": list(CAMERAS),
    }
    summary = json.dumps(meta, indent=2) + "\n"
    (output / "metadata.json").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
