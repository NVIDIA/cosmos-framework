# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the training and export guards on CPU without downloading weights."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preflight import check_precision, layers, weight_files


class PreflightTest(unittest.TestCase):
    def test_capture_order(self):
        self.assertEqual(layers(28, 4, None), [1, 9, 17, 25])
        self.assertEqual(layers(36, 5, None), [1, 9, 17, 25, 33])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            layers(28, 4, [1, 17, 9, 25])
        for ids in ([1, 9, 9, 25], [1, 9, 17, 28], [1, 9, 17]):
            with self.assertRaises(ValueError):
                layers(28, 4, ids)

    def test_precision(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            check_precision(root, {"text_config": {"dtype": "bfloat16"}})
            quant = {"quantization_config": {"quant_method": "fp8"}}
            for cfg in (quant, {"text_config": quant}, {"text_config": {"dtype": "float8_e4m3fn"}}):
                with self.assertRaisesRegex(ValueError, "BF16"):
                    check_precision(root, cfg)
            save_file(
                {
                    "embed_tokens.weight": torch.zeros(1, dtype=torch.bfloat16),
                    "mlp.weight": torch.zeros(1, dtype=torch.float8_e4m3fn),
                },
                root / "model.safetensors",
            )
            with self.assertRaisesRegex(ValueError, "mlp.weight"):
                weight_files(root)
            (root / "hf_quant_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "hf_quant_config"):
                check_precision(root, {})


if __name__ == "__main__":
    unittest.main()
