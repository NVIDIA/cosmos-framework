# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check the two-step training evidence without downloading a model."""

import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

from examples.nano_training_smoke import check_steps
from examples.observe_train import StepObserver


def train(observe):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(649)
        model = torch.nn.Linear(16, 8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
        output = io.StringIO()
        observer = StepObserver(output)

        def run():
            for rate in (0.0, 0.001):
                optimizer.param_groups[0]["lr"] = rate
                optimizer.zero_grad()
                model(torch.randn(4, 16)).square().mean().backward()
                optimizer.step()

        if observe:
            with register_optimizer_step_pre_hook(observer.before), register_optimizer_step_post_hook(observer.after):
                run()
        else:
            run()
        return list(model.parameters()), [json.loads(line) for line in output.getvalue().splitlines()]


class NanoSmokeTest(unittest.TestCase):
    def test_observer_is_read_only_and_distinguishes_zero_rate(self):
        watched, rows = train(True)
        plain, _ = train(False)
        for actual, expected in zip(watched, plain, strict=True):
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(len(rows), 2)
        self.assertGreater(rows[0]["max_abs_grad"], 0)
        self.assertEqual(rows[0]["changed_with_gradient"], 0)
        self.assertGreater(rows[1]["changed_with_gradient"], 0)

    def test_check_every_rank_and_step(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "steps").mkdir()
            for rank in range(4):
                path = work / "steps" / f"rank-{rank}.jsonl"
                rows = [
                    dict(
                        rank=rank,
                        world_size=4,
                        step=step,
                        finite=True,
                        changed_with_gradient=3,
                        max_abs_grad=0.5,
                        max_abs_delta=0.25,
                        learning_rates=[1e-4],
                        peak_allocated_bytes=1024,
                        peak_reserved_bytes=2048,
                    )
                    for step in (1, 2)
                ]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(check_steps(work)["observed_updates"], 8)
            for field, value in (
                ("step", 1),
                ("world_size", 2),
                ("finite", False),
                ("changed_with_gradient", 0),
                ("max_abs_grad", 0.0),
                ("peak_allocated_bytes", 0),
            ):
                with self.subTest(field=field):
                    path.write_text(json.dumps(rows[0]) + "\n" + json.dumps({**rows[1], field: value}) + "\n")
                    with self.assertRaises(ValueError):
                        check_steps(work)
