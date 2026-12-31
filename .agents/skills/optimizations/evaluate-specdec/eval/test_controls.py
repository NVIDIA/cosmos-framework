# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline regression checks. Run with the serving interpreter; no model or GPU needed."""

import argparse
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import measure
import run_pair
from summarize import compare, report, summarize


class ControlsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runs = json.loads((HERE / "fixtures/pair.json").read_text())["runs"][:2]

    def comparison(self):
        return compare(0, 1, self.runs, list(map(summarize, self.runs)))

    def test_quality_is_not_performance(self):
        base, candidate = [run["requests"][0] for run in self.runs]
        for row in (base, candidate):
            row.update(expected="65", check="number", answer="65")
        for valid in ("There are 65.", "65, remaining.", "(65)"):
            candidate["answer"] = valid
            self.assertEqual(self.comparison()["quality_status"], "checks_passed")
        for wrong in ("There are 65,000 bolts.", "1,65", "65e3", "65E+3", "65.5", "64"):
            candidate["answer"] = wrong
            result = self.comparison()
            self.assertTrue(result["performance_comparable"])
            self.assertEqual(result["quality_status"], "regression", wrong)
            self.assertEqual(result["regressions"], ["a"])
            with self.assertRaisesRegex(SystemExit, "Strict quality"):
                report(self.root, self.runs, strict_quality=True)
        self.assertIn("regression", (self.root / "report.md").read_text())
        base["answer"] = "64"
        self.assertEqual(self.comparison()["exact_match"], 1)
        self.assertEqual(self.comparison()["quality_status"], "failed_checks")
        base["expected"] = candidate["expected"] = None
        self.assertEqual(self.comparison()["quality_status"], "unscored")

    def test_autotune_changes_invalidate_ratio(self):
        for run, setting in zip(self.runs, (True, False)):
            run["identity"]["flashinfer_autotune"] = setting
        result = self.comparison()
        self.assertIsNone(result["speedup"])
        self.assertIn("flashinfer_autotune", result["reason"])

    def test_resolved_engine_controls(self):
        log = self.root / "engine.log"
        baseline = (
            "Initializing a V1 LLM engine with config: model='test', dtype=torch.bfloat16, "
            "quantization=None, quantization_config=None, kv_cache_dtype=bfloat16, "
            "enable_flashinfer_autotune=False, other=0\n"
        )
        log.write_text(baseline)
        measure.verify_engine(log)
        for changed in (
            baseline.replace("False", "True"),
            baseline.replace("quantization=None", "quantization=fp8"),
            baseline + "Running FlashInfer autotune\n",
            "",
        ):
            log.write_text(changed)
            with self.assertRaises(ValueError):
                measure.verify_engine(log)

    def test_explicit_replay(self):
        parser = argparse.ArgumentParser()
        measure.options(parser)
        args = parser.parse_args(
            ["--out", str(self.root), "--modality", "video", "--concurrency", "8", "--repeat", "2"]
        )
        with self.assertRaisesRegex(ValueError, "requests-per-pass"):
            measure.workload(args)
        args.requests_per_pass = 8
        barrier = Barrier(8, timeout=10)

        def stream(*_):
            barrier.wait()
            return dict(answer="caption", tokens=2, finish_reason="stop", elapsed_s=1, ttft_ms=1, tpot_ms=1)

        with (
            patch.object(measure, "wait_ready"),
            patch.object(measure, "counters", return_value={}),
            patch.object(measure, "stream", stream),
        ):
            run = measure.measure(args, measure.workload(args), "none", "http://localhost", self.runs[0]["identity"])
        stats = summarize(run)
        self.assertEqual(run["pass_peak_concurrency"], [8, 8])
        self.assertEqual((stats["unique_prompts"], stats["requests"], len(run["warmup_requests"])), (1, 16, 8))
        self.assertEqual(stats["variable_answer_ids"], [])
        run["requests"][1]["answer"] = "a different caption"
        self.assertEqual(summarize(run)["variable_answer_ids"], ["video-caption"])
        run["pass_peak_concurrency"][1] = 7
        missed = summarize(run)
        self.assertFalse(missed["load_reached"])
        result = compare(0, 1, [run, run], [stats, missed])
        self.assertFalse(result["performance_comparable"])
        self.assertIsNone(result["speedup"])

    def test_checkpoint_guards(self):
        draft = self.root / "draft"
        draft.mkdir()
        (self.root / "config.json").write_text('{"num_hidden_layers": 28}')
        (draft / "config.json").write_text(
            json.dumps(
                dict(
                    architectures=["DFlashDraftModel"],
                    block_size=8,
                    num_hidden_layers=4,
                    dflash_config={"target_layer_ids": [1, 17, 9, 25]},
                )
            )
        )
        (draft / "model.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            run_pair.validate_native(argparse.Namespace(model=self.root, draft=draft, length=7))
        weights = self.root / "transformer"
        weights.mkdir()
        path = weights / "model.safetensors"
        save_file({"layer.weight": torch.zeros(1, dtype=torch.bfloat16)}, path)
        run_pair.check_bf16(self.root, {})
        save_file({"layer.weight": torch.zeros(1, dtype=torch.float8_e4m3fn)}, path)
        with self.assertRaisesRegex(ValueError, "expected BF16"):
            run_pair.check_bf16(self.root, {})
        with self.assertRaisesRegex(ValueError, "quantized"):
            run_pair.check_bf16(self.root, {"text_config": {"quantization_config": {"quant_method": "fp8"}}})
        (self.root / "hf_quant_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "hf_quant_config"):
            run_pair.check_bf16(self.root, {})


if __name__ == "__main__":
    unittest.main()
