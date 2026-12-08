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

"""The dataset-driven inference route instantiates framework-owned datasets and imports no frozen root (tracked change item 2)."""

import subprocess
import sys

import pytest

from cosmos_framework.configs.core.legacy_identities import (
    UnsupportedLegacyIdentityError,
    translate_document,
)
from cosmos_framework.inference.preprocessing.dataset_requests import _identity_rewrites
from cosmos_framework.testing.import_boundary import bootstrap_code


def test_a_legacy_dataset_entry_is_rewritten_to_the_framework_twins_before_instantiation() -> None:
    entry = {
        "_target_": "projects.cosmos3.cosmos3.datasets.action.unified_dataset.dataset_entry",
        "dataset": {
            "_target_": "projects.cosmos3.cosmos3.datasets.action.libero_dataset.LiberoDataset",
            "transforms": [
                {"_target_": "projects.cosmos3.cosmos3.datasets.action.utils.transforms.remove_reflection_padding"}
            ],
            "name": "projects.cosmos3.cosmos3.datasets.not_an_identity_key",
        },
        "weight": 1.0,
    }
    translated = translate_document(entry)
    rewrites = _identity_rewrites(entry, translated)
    assert [old for old, _ in rewrites] == [
        "projects.cosmos3.cosmos3.datasets.action.unified_dataset.dataset_entry",
        "projects.cosmos3.cosmos3.datasets.action.libero_dataset.LiberoDataset",
        "projects.cosmos3.cosmos3.datasets.action.utils.transforms.remove_reflection_padding",
    ]
    assert all(new.startswith("cosmos_framework.datasets.generator.") for _, new in rewrites)
    assert translated["dataset"]["name"] == entry["dataset"]["name"]  # plain values are not identities
    assert entry["_target_"].startswith("projects.cosmos3.cosmos3.")  # input untouched


def test_a_frozen_identity_without_a_framework_owner_is_refused_not_resolved() -> None:
    with pytest.raises(UnsupportedLegacyIdentityError):
        translate_document({"_target_": "projects.cosmos3.cosmos3.datasets.no_such_module_for_this_test.factory"})


def test_dataset_route_modules_import_without_the_frozen_roots() -> None:
    """requests → samples → the framework unified dataset and a dataset twin: no frozen module is imported."""
    code = bootstrap_code() + (
        "import cosmos_framework.configs.core.legacy_identities\n"
        "import cosmos_framework.inference.preprocessing.dataset_samples\n"
        "import cosmos_framework.inference.preprocessing.dataset_requests\n"
        "import cosmos_framework.datasets.generator.action.unified_dataset\n"
        "import cosmos_framework.datasets.generator.action.robot_manipulation_dataset\n"
        "print('route imports clean')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "route imports clean" in result.stdout


def test_dataset_route_modules_import_without_the_optional_msc_client() -> None:
    """The CB benchmark environments carry no multistorageclient; the optional MSC backend must not be a hard import."""
    code = bootstrap_code(("multistorageclient",)) + (
        "import cosmos_framework.inference.preprocessing.dataset_requests\n"
        "from cosmos_framework.runtime.io import transient_retry\n"
        "assert 'multistorageclient' not in sys.modules\n"
        "print('msc optional')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "msc optional" in result.stdout
