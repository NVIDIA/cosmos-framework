#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["av==19.0.2", "pillow==13.0.0", "requests==2.34.2"]
# ///
"""CPU regression tests. Run from the Framework root. All model output is simulated."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

SKILL = Path(__file__).resolve().parents[1]
ASSETS = SKILL / "assets"
sys.path.insert(0, str(SKILL / "scripts"))
import benchmark
import compare
import replay


def markers(sid, index, answered=True, probe=False):
    req = f"stream-{sid}-{uuid4()}-deadbeef"
    return ([f"REFILL_PROBE req={req} frame={index}"] if probe else []) + [
        f"REFILL_FRAME req={req} answered={answered} frame={index}",
        f"streaming re-prefill triggered: req={req} prior_max_position=2345 surviving_tokens=123 count=1",
        f"REFILL_DONE req={req} count=1",
    ]


class Measurements(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.root = Path(temp.name)
        self.config = json.loads((ASSETS / "ring.json").read_text())

    def fixture(self, config, count=12, *options):
        src, out = self.root / "request.json", self.root / f"{uuid4()}.json"
        src.write_text(json.dumps(config))
        args = ["replay", "--fixture", "--config", str(src), "--out", str(out), "--frames", str(count), *options]
        with patch.object(sys, "argv", args):
            replay.main()
        result = json.loads(out.read_text())
        self.assertTrue(result["ok"])
        return result

    def test_sampler(self):
        with self.assertWarnsRegex(UserWarning, "measured 4 FPS"):
            runs = [self.fixture(dict(self.config, fps=rate)) for rate in (2, 3, 4)]
        self.assertEqual([r["sampling"]["effective_fps"] for r in runs], [2, 4, 4])
        self.assertEqual([r["sampling"]["stride"] for r in runs], [2, 1, 1])
        hashes = [[e["jpeg_sha256"] for e in r["events"][1:-1]] for r in runs]
        self.assertNotEqual(hashes[0], hashes[1])
        self.assertEqual(hashes[1], hashes[2])
        for event in runs[0]["events"]:
            self.assertGreaterEqual(event["end_unix_ns"], event["start_unix_ns"])
            self.assertGreater(event["start_unix_ns"], 10**18)
        for i, event in enumerate(runs[0]["events"][1:-1]):
            self.assertEqual((event["source_index"], event["source_time_s"]), (2 * i, i / 2))

    def test_server_defaults(self):
        cfg = {"model": "nvidia/cosmos3-nano-reasoner", "system_prompt": "Describe the image."}
        for request in (cfg, dict(cfg, retention=None)):
            created = self.fixture(request, 4)["events"][0]["reply"]
            self.assertEqual(created["model"], cfg["model"])
            self.assertEqual(created["fps"], 1)
            self.assertEqual(created["retention"]["max_video_segments"], 8)
        with self.assertWarnsRegex(UserWarning, "Partial"):
            created = self.fixture(dict(cfg, retention={"max_session_tokens": 5000}), 3)["events"][0]["reply"]
        self.assertEqual(created["retention"]["max_video_segments"], 30)
        self.assertEqual(created["retention"]["max_session_tokens"], 5000)
        override = self.fixture(cfg, 3, "--window", "2")["events"][0]["reply"]
        self.assertEqual(override["retention"]["max_video_segments"], 2)

    def test_loop_and_one_frame(self):
        with self.assertWarnsRegex(UserWarning, "unknown"):
            self.assertIsNone(self.fixture(self.config, 1)["sampling"]["effective_fps"])
        loop = self.fixture(self.config, 28, "--loop")
        self.assertEqual(loop["sampling"]["effective_fps"], 4)
        first, wrapped = loop["events"][1], loop["events"][27]
        self.assertEqual(wrapped["loop_index"], 1)
        self.assertEqual(wrapped["source_time_s"], first["source_time_s"])
        self.assertEqual(wrapped["jpeg_sha256"], first["jpeg_sha256"])

    def test_short_window_warning(self):
        src, out = self.root / "short.csv", self.root / "metrics.json"
        src.write_text("\n".join((ASSETS / "paired.csv").read_text().splitlines()[:7]))
        errors = io.StringIO()
        with patch.object(sys, "argv", ["compare", str(src), "--out", str(out)]), contextlib.redirect_stderr(errors):
            compare.main()
        self.assertIn("WARNING", errors.getvalue())
        result = json.loads(out.read_text())
        self.assertEqual(result["first_eight"]["n"], 1)
        coverage = result["coverage"]
        self.assertEqual((coverage["resets"], coverage["complete_windows"]), (1, 0))
        self.assertEqual(coverage["incomplete_windows"], [{"clip": "turn", "first_exposed": 5, "observations": 1}])

    def test_interleaved_sessions(self):
        a, b = f"sess-{uuid4()}", f"sess-{uuid4()}"
        idle, queued = markers(a, 360), markers(b, 360, False)
        lines = [line for pair in zip(idle, queued) for line in pair]
        for sid, first in ((a, 361), ("23." + b, 360)):
            result = benchmark.boundaries(lines, sid, 400)
            self.assertEqual(result["boundaries"][0]["first_exposed"], first)
            self.assertEqual(result["coverage"]["complete_windows"], 1)
        for bad in (idle[1:], idle[:-1], idle[:1] + idle[-1:], idle + idle):
            with self.assertRaises(ValueError):
                benchmark.boundaries(bad, a, 400)
        self.assertEqual(benchmark.boundaries(idle, a, 361)["coverage"]["complete_windows"], 0)

    def test_streaming_model(self):
        defaults = {"model": "/models/checkpoint"}
        for cfg in ({}, {"model": None}, defaults):
            replay.check_model(cfg, defaults)
        with self.assertRaisesRegex(ValueError, "Omit model"):
            replay.check_model({"model": "nvidia/cosmos3-nano-reasoner"}, defaults)

    def test_limits(self):
        for invalid in (0, -1, 90, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                benchmark.validate_limits(invalid, 100)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                benchmark.validate_limits(0.9, invalid)

    def pair(self, lag=False, *, repeat=False):
        # Synthetic replies and scheduler records over actual OSS client traces.
        with (ASSETS / "ring.csv").open() as file:
            current = [int(row["truth"]) for row in csv.DictReader(file)]
        self.assertEqual((len(current), sum(current), sum(current[17:25])), (26, 16, 5))
        labels = [0, 0, 0] + current[:-3] if lag else current
        cfg = json.loads((ASSETS / "ring_lag3.json").read_text()) if lag else self.config
        probe = 6 if lag else 16
        a, b, log = [self.root / name for name in ("a.json", "b.json", "engine.log")]
        lines = []
        traces = []
        for window in (4, 4 if repeat else 2):
            trace = self.fixture(cfg, 26, "--window", str(window))
            sid = f"sess-{uuid4()}"
            trace["mode"] = "live"
            for event in (trace["events"][0], trace["events"][-1]):
                event["reply"]["session_id"] = sid
            for event, label in zip(trace["events"][1:-1], labels, strict=True):
                event.update(client_ms=window * 20)
                event["reply"]["text"] = "Yes" if label else "No"
            traces.append(trace)
            lines.extend(markers(sid, probe, probe=True))
        log.write_text("\n".join(lines))

        def run(
            name,
            *,
            min_accuracy=0.9,
            max_first_ms=250,
            expect_probe=probe,
            task=None,
            control=False,
            labels=ASSETS / "ring.csv",
        ):
            a.write_text(json.dumps(traces[0]))
            b.write_text(json.dumps(traces[1]))
            return benchmark.score(
                a,
                b,
                labels,
                log,
                self.root / name,
                expect_probe=expect_probe,
                task=task,
                control=control,
                min_accuracy=min_accuracy,
                max_first_ms=max_first_ms,
            )

        return traces, run

    def test_copied_labels_keep_history_task(self):
        traces, run = self.pair(lag=True)
        copy = self.root / "renamed.csv"
        copy.write_bytes((ASSETS / "ring.csv").read_bytes())
        with copy.open() as file:
            current = list(csv.DictReader(file))
        for trace in traces:
            self.assertEqual(trace["task"], "lag3")
            self.assertNotIn("task", trace["request"])
            for event, row in zip(trace["events"][1:-1], current, strict=True):
                event["reply"]["text"] = "Yes" if row["truth"] == "1" else "No"
        for name in ("recorded", "legacy"):
            if name == "legacy":
                for trace in traces:
                    trace.pop("task")
            result = run(name, labels=copy)
            self.assertEqual(result["task"], "lag3")
            self.assertEqual(result["all"]["candidate"]["accuracy"], 16 / 23)
            self.assertTrue(result["recommendation"].startswith("Inconclusive"))
            with self.assertRaisesRegex(ValueError, "--task lag3"):
                run(name + "-wrong", task="current", labels=copy)
        traces[0]["task"] = "current"
        with self.assertRaisesRegex(ValueError, "prompt disagree"):
            run("tampered", labels=copy)

    def test_custom_task_metadata(self):
        config = dict(
            self.config, system_prompt="Detect the indicator from three observations ago.", question="Was it lit?"
        )
        replayed = self.fixture(config, 4, "--task", "lag3")
        self.assertEqual(replayed["task"], "lag3")
        self.assertNotIn("task", replayed["request"])
        self.assertIsNone(self.fixture(config, 4)["task"])
        traces, run = self.pair(lag=True)
        for trace in traces:
            trace["request"].update(system_prompt=config["system_prompt"], question=config["question"])
            trace.pop("task")
        with self.assertRaisesRegex(ValueError, "explicit --task"):
            run("untagged")
        self.assertEqual(run("declared", task="lag3")["all"]["n"], 23)
        traces[0]["task"] = "lag3"
        traces[1]["task"] = "current"
        with self.assertRaisesRegex(ValueError, "tasks differ"):
            run("mixed", task="lag3")
        traces[1]["task"] = "lag3"
        with self.assertRaisesRegex(ValueError, "--task lag3"):
            run("override", task="current")
        self.assertEqual(run("inferred")["task"], "lag3")

    def test_control(self):
        traces, run = self.pair(repeat=True)
        with self.assertRaisesRegex(ValueError, "--control"):
            run("unmarked")
        for event in traces[1]["events"][1:-1]:
            event["client_ms"] = 70
        self.assertIsNone(run("faster", control=True)["recommendation"])
        traces[1]["events"][18]["reply"]["text"] = "No"
        traces[1]["events"][18]["client_ms"] = 130
        result = run("control", control=True)
        self.assertEqual(result["mode"], "control")
        self.assertIsNone(result["recommendation"])
        self.assertEqual(result["first_eight"]["disagreements"], 1)
        variation = result["repeatability"]
        self.assertEqual(variation["disagreements"], 1)
        self.assertEqual(variation["disagreement_rate"], 1 / 26)
        self.assertEqual(variation["p50_delta_ms"], -10)
        self.assertEqual(variation["p95_delta_ms"], -10)
        self.assertEqual(variation["median_abs_delta_ms"], 10)
        self.assertEqual(variation["max_abs_delta_ms"], 50)
        self.assertTrue(variation["matched_resets"])
        traces[1]["request"]["sampling"]["temperature"] = 0.5
        with self.assertRaisesRegex(ValueError, "matching"):
            run("changed", control=True)

    def test_control_excludes_unscored_prefix(self):
        traces, run = self.pair(lag=True, repeat=True)
        traces[1]["events"][1].update(client_ms=5000)
        traces[1]["events"][1]["reply"]["text"] = "Yes"
        result = run("lagcontrol", control=True, max_first_ms=None, min_accuracy=None)
        self.assertEqual(result["all"]["n"], 23)
        self.assertEqual(result["repeatability"]["max_abs_delta_ms"], 0)
        self.assertEqual(result["repeatability"]["disagreements"], 0)
        self.assertIsNone(result["recommendation"])

    def test_missing_limits_and_poor_quality(self):
        traces, run = self.pair()
        for i, (floor, deadline) in enumerate(((None, None), (0.9, None), (None, 250))):
            result = run(str(i), min_accuracy=floor, max_first_ms=deadline)
            self.assertTrue(result["recommendation"].startswith("Inconclusive"))
            self.assertEqual(result["limits"], {"min_accuracy": floor, "max_first_ms": deadline})
            self.assertEqual(result["all"]["candidate"]["accuracy"], 1)
        for trace in traces:
            for index, event in enumerate(trace["events"][1:-1]):
                # Preserve just one TP and one TN within the first eight.
                if index not in (17, 22):
                    event["reply"]["text"] = "No" if event["reply"]["text"] == "Yes" else "Yes"
        result = run("poor")
        for name in ("baseline", "candidate"):
            stats = result["all"][name]
            self.assertEqual((stats["accuracy"], stats["fn"], stats["fp"]), (2 / 26, 15, 9))
        self.assertTrue(result["recommendation"].startswith("Inconclusive"))
        self.assertIn("Baseline accuracy", result["recommendation"])

    def test_spike_hidden_by_p95(self):
        traces, run = self.pair()
        first = traces[1]["events"][18]
        first["client_ms"] = 5000
        result = run("spike")
        self.assertEqual(result["all"]["candidate"]["p95_ms"], 40)
        self.assertEqual(result["all"]["baseline"]["p95_ms"], 80)
        self.assertEqual(result["arms"]["candidate"]["max_first_ms"], 5000)
        self.assertIn("5000 ms", result["recommendation"])
        self.assertTrue(result["recommendation"].startswith("Keep"))
        first["client_ms"] = 250
        self.assertTrue(run("equal")["recommendation"].startswith("Advance"))
        traces[0]["events"][18]["client_ms"] = 251
        self.assertTrue(run("baseline_late")["recommendation"].startswith("Inconclusive"))

    def test_multiple_resets(self):
        traces, run = self.pair()
        log = self.root / "engine.log"
        lines = []
        for line in log.read_text().splitlines():
            if line.startswith("REFILL_DONE"):
                req = line.split()[1]
                lines.extend(
                    [
                        f"REFILL_FRAME {req} answered=True frame=17",
                        f"streaming re-prefill triggered: {req} prior_max_position=3320 surviving_tokens=548 count=2",
                    ]
                )
                line = line.replace("count=1", "count=2")
            lines.append(line)
        log.write_text("\n".join(lines))
        traces[1]["events"][19]["client_ms"] = 501
        result = run("second_late")
        self.assertEqual(result["coverage"]["complete_windows"], 2)
        self.assertEqual(result["first_eight"]["n"], 9)
        self.assertEqual(result["first_exposed"]["n"], 2)
        self.assertEqual(result["arms"]["candidate"]["max_first_ms"], 501)
        self.assertTrue(result["recommendation"].startswith("Keep"))
        self.assertIn("501 ms", result["recommendation"])

    def test_delayed_answers(self):
        traces, run = self.pair(lag=True)
        result = run("history")
        self.assertTrue(result["recommendation"].startswith("Advance"))
        self.assertEqual((result["unscored_prefix"], result["all"]["n"], result["history_changes"]["n"]), (3, 23, 7))
        self.assertEqual(result["first_eight"]["candidate"]["tp"], 5)
        self.assertEqual(result["first_eight"]["candidate"]["tn"], 3)
        self.assertEqual(result["arms"]["candidate"]["boundaries"][0]["first_exposed"], 7)
        path = self.root / "history" / "paired.csv"
        with path.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["truth"] for row in rows[:4]], ["", "", "", "1"])
        self.assertEqual([row["truth"] for row in rows[7:15]], list("00011111"))
        with path.open() as file:
            self.assertEqual(compare.compare(file)["all"], result["all"])
        # A model that always describes the current image should fail every change.
        for event, row in zip(traces[1]["events"][1:-1], rows, strict=True):
            event["reply"]["text"] = "Yes" if row["current_truth"] == "1" else "No"
        bad = run("current_only")
        self.assertEqual(bad["history_changes"]["candidate"]["accuracy"], 0)
        self.assertEqual(bad["all"]["candidate"]["accuracy"], 16 / 23)
        self.assertTrue(bad["recommendation"].startswith("Keep"))
        with self.assertRaisesRegex(ValueError, "prompt disagree"):
            run("wrong_prompt", task="current")

    def test_pair(self):
        traces, run = self.pair()
        trace = traces[1]
        with self.assertRaisesRegex(ValueError, "identical window"):
            run("different", control=True)
        result = run("pass")
        self.assertEqual(result["first_eight"]["n"], 8)
        self.assertTrue(result["recommendation"].startswith("Advance"))
        reset = result["arms"]["candidate"]["boundaries"][0]
        self.assertEqual(reset["exposure"]["source_time_s"], 4.25)
        self.assertEqual(reset["exposure"]["start_unix_ns"], trace["events"][18]["start_unix_ns"])
        result["all"]["candidate"]["p95_ms"] = 90
        self.assertTrue(benchmark.decision(result).startswith("Keep"))
        result["arms"]["candidate"]["coverage"] = compare.coverage([{"observations": 1}])
        self.assertTrue(benchmark.decision(result).startswith("Inconclusive"))
        with self.assertRaisesRegex(ValueError, "missing the controlled"):
            run("probe", expect_probe=15)
        trace["events"][18]["reply"]["text"] = "No"
        result = run("fail")
        self.assertEqual(result["first_eight"]["candidate"]["fn"], 1)
        self.assertTrue(result["recommendation"].startswith("Keep"))
        self.assertIn("first_eight", result["recommendation"])
        self.assertIn("misses changed", run("relative", min_accuracy=0.8)["recommendation"])
        trace["events"][1]["jpeg_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Image mismatch"):
            run("misaligned")


if __name__ == "__main__":
    unittest.main()
