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

"""Exercise the cross-Python metadata failure without loading model weights."""

import pickle
import sys
import tempfile
import unittest
from pathlib import Path, PosixPath

import pytest
from torch.distributed.checkpoint.filesystem import FileSystemReader as TorchFileSystemReader
from torch.distributed.checkpoint.metadata import Metadata, StorageMeta

from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class MetadataCompatibilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory: Path = Path(self.temporary.name)

    def metadata_bytes(self, module: bytes) -> bytes:
        metadata = Metadata(
            state_dict_metadata={},
            storage_meta=StorageMeta(checkpoint_id=PosixPath("/unchanged/checkpoint"), save_id="save-id"),
        )
        payload = pickle.dumps(metadata, protocol=0)
        # The protocol-0 GLOBAL operand models the actual Python 3.13 module
        # relocation while keeping its constructor arguments and payload intact.
        payload = payload.replace(b"cpathlib._local\nPosixPath\n", b"cpathlib\nPosixPath\n")
        self.assertIn(b"cpathlib\nPosixPath\n", payload)
        return payload.replace(b"cpathlib\nPosixPath\n", b"c" + module + b"\nPosixPath\n")

    def test_python313_path_reads_without_changing_metadata_bytes(self) -> None:
        payload = self.metadata_bytes(b"pathlib._local")
        path = self.directory / ".metadata"
        path.write_bytes(payload)
        if sys.version_info < (3, 13):
            loaded_compatibility_module = sys.modules.pop("pathlib._local", None)
            try:
                with self.assertRaises(ModuleNotFoundError):
                    TorchFileSystemReader(self.directory).read_metadata()
            finally:
                if loaded_compatibility_module is not None:
                    sys.modules["pathlib._local"] = loaded_compatibility_module
        reader = FileSystemReader(self.directory)
        metadata = reader.read_metadata()
        assert metadata.storage_meta is not None
        self.assertEqual(metadata.storage_meta.checkpoint_id, PosixPath("/unchanged/checkpoint"))
        self.assertIs(type(metadata.storage_meta.checkpoint_id), PosixPath)
        self.assertEqual(metadata.storage_meta.save_id, "save-id")
        self.assertEqual(metadata.storage_meta.load_id, reader.load_id)
        self.assertEqual(path.read_bytes(), payload)

    def test_native_path_and_rank_local_metadata_keep_native_behavior(self) -> None:
        payload = self.metadata_bytes(b"pathlib")
        (self.directory / "__3.metadata").write_bytes(payload)
        reader = FileSystemReader(self.directory)
        metadata = reader.read_metadata(rank=3)
        assert metadata.storage_meta is not None
        self.assertEqual(metadata.storage_meta.checkpoint_id, PosixPath("/unchanged/checkpoint"))
        self.assertEqual(metadata.storage_meta.load_id, reader.load_id)
        with self.assertRaises(FileNotFoundError):
            reader.read_metadata(rank=4)

    def test_unrelated_unknown_module_is_not_aliased(self) -> None:
        (self.directory / ".metadata").write_bytes(self.metadata_bytes(b"unknown_path_module"))
        # The allow-listed reader refuses the unknown global before any import is attempted.
        with self.assertRaisesRegex(ValueError, "forbidden global unknown_path_module.PosixPath"):
            FileSystemReader(self.directory).read_metadata()


if __name__ == "__main__":
    unittest.main()
