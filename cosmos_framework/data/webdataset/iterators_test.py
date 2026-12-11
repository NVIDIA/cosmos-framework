# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest

from cosmos_framework.data.webdataset import iterators

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _MissingObjectBackend:
    def size(self, filepath: str) -> int:
        raise FileNotFoundError(filepath)


def test_gopen_s3_does_not_retry_missing_object(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr(iterators.time, "sleep", sleep_calls.append)

    with pytest.raises(FileNotFoundError):
        iterators.gopen_s3(
            ("missing.tar", "dataset"),
            easy_io_backends={"dataset": _MissingObjectBackend()},
            s3_bucket_name={"dataset": "bucket"},
        )

    assert sleep_calls == []
