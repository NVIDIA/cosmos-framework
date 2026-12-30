# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU regressions for the served-port verifier and packaged NIM comparison."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import check_served_port as port

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import nim_comparison as nim


class PortChecks(unittest.TestCase):
    def budget(self, method, frames, total, kept):
        row = {
            "sampled_frames": frames,
            "input_visual": total,
            "kept_visual": kept,
            "rate": 0 if method in ("original", "zero") else 0.5,
        }
        port.verify_budget(row, method, method)

    def test_exact_budgets(self):
        for method in ("evs", "vidcom2"):
            for frames, total in ((4, 64), (8, 128), (3, 15)):
                with self.subTest(method=method, frames=frames):
                    self.budget(method, frames, total, total // 2)
                    with self.assertRaisesRegex(ValueError, "expected"):
                        self.budget(method, frames, total, total - 1)
            with self.assertRaisesRegex(ValueError, "equal grids"):
                self.budget(method, 3, 16, 8)
        for method in ("original", "zero"):
            self.budget(method, 4, 64, 64)
            with self.assertRaisesRegex(ValueError, "expected 64"):
                self.budget(method, 4, 64, 32)

    def test_selector_specific_minimum(self):
        for method, expected in (("evs", 16), ("vidcom2", 8)):
            self.budget(method, 1, 16, expected)
            with self.assertRaisesRegex(ValueError, "expected"):
                self.budget(method, 1, 16, 24 - expected)
        self.budget("evs", 8, 8, 4)
        self.budget("vidcom2", 8, 8, 8)

    def test_probe_compares_actual_rows_in_order(self):
        fixture = json.loads((SKILL / "eval/selector-probe.json").read_text())
        packed = {
            method: [fixture["pooled_rows"][i] for i in indices] + [fixture["newline"]]
            for method, indices in fixture["reference_indices"].items()
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "selector-probe.json"
            path.write_text(json.dumps(packed))
            port.verify_selector_probe(root)
            for wrong in (packed["evs"], packed["vidcom2"][::-1], packed["vidcom2"][:-1]):
                path.write_text(json.dumps({**packed, "vidcom2": wrong}))
                with self.assertRaisesRegex(ValueError, "vidcom2"):
                    port.verify_selector_probe(root)

    def test_standalone_and_batch_step_ids_must_be_distinct(self):
        def row(bid):
            return {} if bid is None else {"batch_id": bid}

        port.verify_step_ids("evs", row("a"), row("b"), row("c"), row("c"))
        for ids, pattern in (
            (("c", "c", "c", "c"), "distinct"),
            (("a", "a", "c", "c"), "distinct"),
            ((None, None, "c", "c"), "standalone"),
            (("a", "b", "c", "d"), "mixed batch"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                port.verify_step_ids("evs", *(row(i) for i in ids))


class ProfileChecks(unittest.TestCase):
    def test_all_six_launches_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            requests = []
            run = {
                "metadata": {"selectedModelProfileId": "nano-bf16"},
                "clip_sha256": "same",
                "model": "cosmos",
                "question": "Describe.",
                "fps": 4,
                "samples": [{"ttft_ms": 12}],
            }
            for name in ("baseline", "evs", "vidcom2"):
                arm = root / name
                arm.mkdir()
                for filename in ("timing.json", "audit-request.json"):
                    path = arm / filename
                    requests.append(path)
                    path.write_text(json.dumps(run))
                shapes = [{"stage": "encoder", "rows": [64], "grids": [[4, 8, 8]], "pruning": name != "baseline"}]
                if name != "baseline":
                    shapes.append({"stage": "retained", "method": name, "rate": 0.5, "rows": 32})
                (arm / "shapes.jsonl").write_text("\n".join(map(json.dumps, shapes)))
            output = io.StringIO()
            with redirect_stdout(output):
                nim.summarize(root)
            rows = json.loads(output.getvalue())
            self.assertEqual([r["selectedModelProfileId"] for r in rows], ["nano-bf16"] * 3)
            for path in requests:
                for metadata in ({}, {"selectedModelProfileId": " "}, {"selectedModelProfileId": "other"}):
                    with self.subTest(path=path, metadata=metadata):
                        path.write_text(json.dumps({**run, "metadata": metadata}))
                        with self.assertRaisesRegex(ValueError, "selectedModelProfileId"):
                            nim.summarize(root)
                path.write_text(json.dumps(run))


if __name__ == "__main__":
    unittest.main()
