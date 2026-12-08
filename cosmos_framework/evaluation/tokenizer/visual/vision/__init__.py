# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Vision-task reconstruction quality benchmark for video tokenizers.

Measures how much task-relevant information a tokenizer destroys when a vision
task's ground truth is encoded into task-space RGB, reconstructed by the
tokenizer (encode + decode with no generation step, so the score is the ceiling
any generator built on the tokenizer can reach), decoded back into task space,
and scored against the ground truth with the task's standard metrics.

Task families:

- ``depth``: metric depth -> Barron + RGB-cube-edge colormap (VisionBanana
  convention) -> tokenizer -> decode -> absolute (no-alignment) delta1 / AbsRel
  on 7 benchmarks (NYUv2, KITTI, ETH3D, DIODE-Indoor, iBims-1, nuScenes,
  DIODE-Outdoor).
- ``normal``: surface normal -> direct (n+1)/2 RGB encoding -> tokenizer ->
  decode -> mean angular error on 5 benchmarks (NYUv2, ScanNet, iBims-1,
  Virtual KITTI, DIODE-Indoor).
- ``seg``: semantic labels -> distinct-palette painting -> tokenizer ->
  connectivity-guarded palette decode -> mIoU on ADE20K val (150 classes) and
  Cityscapes val (19 classes, GT-present vocabulary).

The only variable between runs is the tokenizer; codecs, ground truth, valid
masks and metric calls are shared, so score deltas are attributable to the
tokenizer alone. See README.md in this directory for dataset locations, launch
commands and current reference results.

Submodules: ``codecs`` / ``seg_decode`` / ``metrics`` are numpy-only (safe to
import without torch); ``data``, ``runner`` and ``cli`` carry the evaluation
runtime. The CLI entry point is ``__main__`` (``python -m ...vision``).
"""
