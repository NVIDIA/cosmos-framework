# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""G2a (declared): the export tools are scripts -- ``export_model.py`` and its siblings run ``init_script`` at import, which turns torch's
global autograd off for the process (``script_init._init_script``: ``torch.set_grad_enabled(False)``), exactly as legacy's
``scripts/export_model.py`` does in legacy's own test session. In one pytest process that leaks into every test collected or run after the
first import of such a module (the trainer / manifest suites then fail with "element 0 of tensors does not require grad"). This conftest
pins the process-wide torch mode for the tests of this directory: the mode seen when pytest first imports it is restored after collection
and after every test here, so the import-time initialization stays legacy-faithful while the process keeps its state.
"""

import pytest
import torch

_MODE = (torch.is_grad_enabled(), torch.is_inference_mode_enabled())


def _restore() -> None:
    torch.set_grad_enabled(_MODE[0])


def pytest_collection_finish(session: pytest.Session) -> None:
    _restore()


@pytest.fixture(autouse=True)
def _restore_torch_mode_after_each_test():
    yield
    _restore()
