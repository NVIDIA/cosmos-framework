---
license: cc-by-4.0
pretty_name: YAM Bimanual FailureGen (Unannotated)
task_categories:
- robotics
language:
- en
tags:
- robotics
- bimanual-manipulation
- failure-detection
- failure-generation
- robot-learning
- video
- lerobot
size_categories:
- n<1K
---

# YAM Bimanual FailureGen (Unannotated)

## Dataset description

Real robot recordings collected by NVIDIA from a bimanual YAM reel-transfer
setup. The robot picks up a reel, transfers it between its grippers, and places
it in a receiving bin. The collection contains 80 episodes with synchronized
three-view RGB video, robot joint/gripper state, and commanded actions.

These are recorded robot executions. Synthetic continuations generated with
Cosmos are not included. Failure-event, task-phase, and episode-outcome
annotations are not distributed. Task descriptions and standard LeRobot
telemetry/episode metadata are retained; "unannotated" refers to the omitted
failure and phase annotations.

## License and attribution

**Dataset owner:** NVIDIA Corporation. NVIDIA collected the recordings; no
external source dataset is included in this repository.

**Data license:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
It covers the NVIDIA-collected recordings, robot telemetry, and accompanying
dataset metadata. The full text is included in
[`LICENSE`](https://huggingface.co/datasets/nvidia/yam-bimanual-failuregen-unannotated/blob/main/LICENSE).

**Attribution:** NVIDIA Corporation, *YAM Bimanual FailureGen*.
Credit NVIDIA, link to this dataset and the license, and indicate any changes
when sharing the data or adaptations, as required by the license.

Copyright (c) 2026 NVIDIA Corporation & Affiliates.

**Version:** v1.0.

## Contents and format

The recordings use LeRobot v2.1 format:

- `data/chunk-000/episode_*.parquet`: robot state, commanded actions, and
  frame-aligned telemetry at 30 Hz. Each state/action vector has 14 values:
  six arm joints and one gripper value per arm.
- `videos/chunk-000/observation.images.overhead/episode_*.mp4`: overhead video.
- `videos/chunk-000/observation.images.wrist_left/episode_*.mp4`: left-wrist video.
- `videos/chunk-000/observation.images.wrist_right/episode_*.mp4`: right-wrist video.
- `meta/`: collection, episode, task, and modality metadata.

The collection metadata reports 80 episodes, 44,129 aligned frames, and 240
videos. The videos are H.264 MP4 at 640 × 480 resolution and 30 FPS. The episode
timelines total approximately 24.5 minutes; three camera views record each
timeline. Video and telemetry use a common episode time base.

## Intended use and preparation

The recordings can support robot-dynamics adaptation, action-conditioned video
generation, and failure-detection research after users prepare the annotations
and representations required by their workflow. No failure-detection labels or
evaluation protocol are supplied.

For the FailureGen YAM workflow, independently prepare reviewed annotations,
episode splits, and a compatible end-effector export. The raw 14-D joint/gripper
vectors are not the normalized 20-D relative EEF actions consumed by the adapted
FD checkpoint.

The [separate inference bundle](https://huggingface.co/nvidia/failure-gen-yam-bimanual-inference)
provides a matching checkpoint, normalizer, and six prepared example episodes.
The default three-example inference recipe does not require downloading this
full collection. FD/ID adaptation is an optional path for compatible training
inputs; downstream failure-detector training is a separate workflow.

## Limitations

The collection covers one task in one robot setup and is not a general-purpose
robotics benchmark. It includes recordings used to adapt the supplied dynamics
checkpoint and should not be treated as an independent held-out evaluation of
that checkpoint. Users must define suitable splits, annotations, and evaluation
criteria for their own experiments.

## Download

Authenticate with `hf auth login` when repository access is restricted, then run:

```bash
hf download nvidia/yam-bimanual-failuregen-unannotated --repo-type dataset --local-dir yam-bimanual-failuregen-unannotated
```
