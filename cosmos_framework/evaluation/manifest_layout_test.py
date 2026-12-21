# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from cosmos_framework.evaluation.evaluation_manifest import collect_generation_manifest, file_sha256


class GenerationManifestLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "results"
        self.rows = self.root.parent / "input.jsonl"
        self.manifest = self.root.parent / "manifest.json"

    @staticmethod
    def write(directory: Path, name: str, seed: int, *, receipt: bool) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "vision.jpg").write_bytes(str(seed).encode())
        if receipt:
            args = {"name": name, "seed": seed, "num_outputs": 1}
            (directory / "sample_args.json").write_text(json.dumps(args))
            (directory / "sample_outputs.json").write_text(json.dumps({"status": "success", "args": args}))

    def test_changes_fail_before_writing_run_ids_or_uuid_artifacts(self) -> None:
        for schema, receipt, counts in itertools.product((1, 2), (False, True), ((1, 2), (2, 1), (3, 2))):
            before, after = counts
            with self.subTest(schema=schema, receipt=receipt, counts=counts):
                root = self.root / f"{schema}-{receipt}-{before}-{after}"
                self.rows.write_text(
                    json.dumps({"name": "earlier", "seed": 88})
                    + "\n"
                    + json.dumps({"name": "sample", "seed": 3035, "num_outputs": after})
                    + "\n"
                )
                self.write(root / "earlier", "earlier", 88, receipt=True)
                sample = root / "sample"
                for count, seed in ((before, 2025), (after, 3035)):
                    for i in range(count):
                        self.write(sample if count == 1 else sample / str(i), "sample", seed + i, receipt=receipt)

                def inventory() -> dict[Path, tuple[int, str]]:
                    return {p: (p.stat().st_mtime_ns, file_sha256(p)) for p in root.rglob("*") if p.is_file()}

                previous = inventory()
                error = "outside num_outputs" if before == 3 else "both flat and indexed"
                with self.assertRaisesRegex(ValueError, error):
                    collect_generation_manifest(
                        input_jsonl=self.rows,
                        output_dir=root,
                        manifest_out=self.manifest,
                        checkpoint_path="checkpoint",
                        manifest_schema_version=schema,
                        materialize_uuid_artifacts=True,
                    )
                self.assertFalse(self.manifest.exists())
                self.assertEqual(inventory(), previous)

    def test_interrupted_multi_output_cannot_substitute_a_previous_result(self) -> None:
        for schema, receipt, layout in itertools.product((1, 2), (False, True), ("flat", "missing_zero", "implicit")):
            with self.subTest(schema=schema, receipt=receipt, layout=layout):
                root = self.root / f"{schema}-{receipt}-{layout}"
                row = {"name": "sample", "seed": 18}
                if layout != "implicit":
                    row["num_outputs"] = 2
                self.rows.write_text(json.dumps(row) + "\n")
                sample = root / "sample"
                # An empty /0 left by an interrupted rerun does not constitute output zero.
                (sample / "0").mkdir(parents=True)
                self.write(sample if layout == "flat" else sample / "1", "sample", 0, receipt=receipt)
                previous = set(root.rglob("*"))
                error = "flat output.*num_outputs=2" if layout == "flat" else "missing output index 0"
                with self.assertRaisesRegex(ValueError, error):
                    collect_generation_manifest(
                        input_jsonl=self.rows,
                        output_dir=root,
                        manifest_out=self.manifest,
                        checkpoint_path="checkpoint",
                        manifest_schema_version=schema,
                        materialize_uuid_artifacts=True,
                    )
                self.assertFalse(self.manifest.exists())
                self.assertEqual(set(root.rglob("*")), previous)

    def test_explicit_multi_output_preserves_missing_and_skipped_rows(self) -> None:
        for case in ("missing", "skip"):
            with self.subTest(case=case):
                root = self.root / case
                self.rows.write_text(json.dumps({"name": "sample", "num_outputs": 2}) + "\n")
                sample = root / "sample"
                sample.mkdir(parents=True)
                if case == "skip":
                    (sample / "sample_outputs.json").write_text(json.dumps({"status": "skip"}))
                result = collect_generation_manifest(
                    input_jsonl=self.rows, output_dir=root, checkpoint_path="checkpoint"
                )
                self.assertEqual(result["artifacts"][0]["status"], case)
                self.assertEqual(any(i["code"] == "unresolved_sample_row" for i in result["issues"]), case == "missing")

    def test_valid_layouts(self) -> None:
        for case in (
            "flat",
            "empty",
            "numeric",
            "numeric_args_only",
            "legacy",
            "multi_first",
            "multi",
            "multi_explicit",
        ):
            with self.subTest(case=case):
                root = self.root / case
                row = {"name": "sample", "seed": 73}
                if case in ("multi_explicit", "multi_first"):
                    row["num_outputs"] = 2
                self.rows.write_text(json.dumps(row) + "\n")
                sample = root / "sample"
                indexed = case == "legacy" or case.startswith("multi")
                primary = sample / "0" if indexed else sample
                self.write(primary, "sample", 73, receipt=True)
                if case.startswith("numeric"):
                    self.write(sample / "0", "sample/0", 84, receipt=True)
                    if case == "numeric_args_only":
                        (sample / "0" / "sample_outputs.json").unlink()
                elif case == "empty":
                    (sample / "0").mkdir()
                elif case in ("multi", "multi_explicit"):
                    self.write(sample / "1", "sample", 74, receipt=True)
                result = collect_generation_manifest(
                    input_jsonl=self.rows, output_dir=root, checkpoint_path="checkpoint"
                )
                self.assertEqual(
                    result["artifacts"][0]["media"]["relpath"], (primary / "vision.jpg").relative_to(root).as_posix()
                )
                self.assertEqual(
                    any(i["code"] == "multiple_indexed_generations" for i in result["issues"]),
                    case in ("multi", "multi_explicit"),
                )
