# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU contract tests. All video pixels and captions in this test are synthetic."""

import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import lpips
import numpy as np
import torch


HELPERS = Path(__file__).resolve().parent
module_spec = importlib.util.spec_from_file_location("bonsai_benchmark_verify", HELPERS / "verify.py")
verify = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(verify)
GALLERY = ("hero", "before", "after", "before-after", "stretch_orchard", "stretch_bedded")


def write_clip(path, *, size=(64, 48), frames=3, fps=15, bias=0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV needs an MP4 writer")
        for i in range(frames):
            frame = np.full((size[1], size[0], 3), (i * 3 % 96 + bias, 30, 150), np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class BenchmarkTest(unittest.TestCase):
    def test_generations_have_exact_length_size_and_rate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.mp4"
            write_clip(path, size=(1280, 720), frames=3)
            verify.check_video(path, 3)
            for frames in (2, 4):
                with self.assertRaisesRegex(ValueError, "decoded 3"):
                    verify.check_video(path, frames)
            write_clip(path, size=(1280, 720), fps=5)
            with self.assertRaisesRegex(ValueError, "15 fps"):
                verify.check_video(path, 3)
            write_clip(path)
            with self.assertRaisesRegex(ValueError, "1280x720"):
                verify.check_video(path, 3)

    def test_partner_spec_score_and_gallery_contracts(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            data = work / "dataset"
            data.mkdir()
            gt, base = work / "gt.mp4", work / "base.mp4"
            write_clip(gt)
            write_clip(base, bias=15)
            with (data / "metadata.csv").open("w", newline="") as stream:
                metadata = csv.writer(stream)
                metadata.writerow(["id", "split", "eval_panel", "crop", "motion_class", "caption"])
                for cohort, clips in verify.CLIPS.items():
                    for clip in clips:
                        crop = clip.split("_")[0]
                        metadata.writerow([clip, "test" if cohort == "panel" else "stretch", cohort == "panel",
                                           crop, "straight", f"Synthetic fixture for {clip}"])
                        path = data / "clips" / clip
                        path.mkdir(parents=True)
                        for modality in ("rgb", "seg", "depth"):
                            os.link(gt, path / f"{modality}.mp4")

            # Exercise LPIPS preprocessing, AlexNet forward and averaging without downloading weights.
            # These fixture scores are only tested for identity/direction/shape, never used as baseline values.
            torch.manual_seed(2026)
            net = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False).eval()
            for cohort, expected_specs in (("panel", 24), ("stretch", 8)):
                out = work / cohort
                subprocess.run([sys.executable, str(HELPERS / "make_specs.py"), str(data), str(out),
                                "--set", cohort], check=True)
                verify.verify(out, cohort)
                specs = sorted((out / "specs").glob("*.json"))
                self.assertEqual(len(specs), expected_specs)
                for spec in specs:
                    for label, source in (("base", base), ("lora", gt)):
                        dest = out / label / spec.stem
                        dest.mkdir(parents=True)
                        os.link(source, dest / "vision.mp4")
                with patch.object(sys, "argv", ["score.py", str(data), str(out)]), patch.object(lpips, "LPIPS", return_value=net):
                    runpy.run_path(str(HELPERS / "score.py"), run_name="__main__")
                with (out / "metrics.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 2 * expected_specs)
                for row in rows:
                    for metric in ("psnr", "ssim", "lpips", "sat_gap", "bright_gap", "motion_ratio"):
                        self.assertTrue(math.isfinite(float(row[metric])))
                    if row["model"] == "lora":
                        self.assertAlmostEqual(float(row["ssim"]), 1.0)
                        self.assertAlmostEqual(float(row["lpips"]), 0.0)
                        self.assertAlmostEqual(float(row["motion_ratio"]), 1.0)
                summary = json.loads((out / "metrics.json").read_text())["summary"]
                self.assertEqual(set(summary), {"vineyard"} if cohort == "panel" else {"orchard", "strawberry"})
                n = 6 if cohort == "panel" else 2
                for by_mode in summary.values():
                    self.assertEqual(set(by_mode), set(verify.MODES[cohort]))
                    for entry in by_mode.values():
                        self.assertEqual(entry["lora"]["clips"], n)
                        self.assertEqual(entry["lora_better_on"]["psnr"], f"{n}/{n}")

            media = work / "gallery"
            gallery_inputs = [sys.executable, str(HELPERS / "make_media.py"), str(data),
                              str(work / "panel"), str(work / "stretch")]
            subprocess.run([*gallery_inputs, str(media)], check=True)
            expected = {name + suffix for name in GALLERY for suffix in (".mp4", ".gif", "_poster.jpg")}
            self.assertEqual({p.name for p in media.iterdir()}, expected)
            repeat = work / "repeat"
            subprocess.run([*gallery_inputs, str(repeat)], check=True)
            for name in expected:
                self.assertEqual(hashlib.sha256((media / name).read_bytes()).digest(),
                                 hashlib.sha256((repeat / name).read_bytes()).digest(), name)
            for name in GALLERY:
                self.assertEqual((media / (name + ".gif")).read_bytes()[:3], b"GIF")
                self.assertIsNotNone(cv2.imread(str(media / (name + "_poster.jpg"))))
                capture = cv2.VideoCapture(str(media / (name + ".mp4")))
                try:
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
                    self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 15)
                    self.assertTrue(capture.read()[0])
                finally:
                    capture.release()
            (work / "panel" / "specs" / "vineyard_test_021__segdepth.json").unlink()
            with self.assertRaisesRegex(ValueError, "vineyard_test_021__segdepth"):
                verify.verify(work / "panel", "panel")


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
