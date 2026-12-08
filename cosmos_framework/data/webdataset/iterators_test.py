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
