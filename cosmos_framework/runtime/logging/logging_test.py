# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest

from cosmos_framework.runtime.logging import log


@pytest.mark.L0
def test_level_functions_write_through_sink(tmp_path):
    path = tmp_path / "out.log"
    log.init_loguru_file(str(path))
    log.info("hello-info")
    log.warning("hello-warning")
    # init_loguru_file adds the sink with enqueue=True: a background thread writes each message, so wait for the
    # queue to drain before reading the file (loguru's logger.complete()).
    log.logger.complete()
    text = path.read_text()
    assert "hello-info" in text
    assert "hello-warning" in text


@pytest.mark.L0
def test_rank0_only_default_is_true():
    import inspect

    for name in ("trace", "debug", "info", "success", "warning", "error", "critical", "exception"):
        params = inspect.signature(getattr(log, name)).parameters
        assert params["rank0_only"].default is True
