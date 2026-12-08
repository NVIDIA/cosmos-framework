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

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def config_package(tmp_path: Path) -> Path:
    package = tmp_path / "sample_configs"
    package.mkdir()
    (package / "__init__.py").write_text("registered = []\n")
    (package / "recipe.py").write_text("from sample_configs import registered\nregistered.append('recipe')\n")
    (package / "test_recipe.py").write_text("raise RuntimeError('test-only dependency imported')\n")
    nested = package / "recipe_test"
    nested.mkdir()
    (nested / "__init__.py").write_text("")
    (nested / "recipe.py").write_text(
        "from sample_configs import registered\nregistered.append('recipe_test.recipe')\n"
    )
    (nested / "recipe_test.py").write_text("raise RuntimeError('test-only dependency imported')\n")
    return tmp_path


def test_config_discovery_skips_test_files_but_preserves_recipes_in_test_named_packages(config_package: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cosmos_framework.configs.base.config import import_all_modules_from_package; "
            "import_all_modules_from_package('sample_configs', reload=True, skip_tests=True); "
            "from sample_configs import registered; "
            "import json; from pathlib import Path; "
            "Path('registered.json').write_text(json.dumps(sorted(registered)))",
        ],
        cwd=config_package,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads((config_package / "registered.json").read_text()) == ["recipe", "recipe_test.recipe"]


def test_config_discovery_includes_test_named_modules_by_default(config_package: Path) -> None:
    (config_package / "sample_configs" / "test_recipe.py").write_text(
        "from sample_configs import registered\nregistered.append('test_recipe')\n"
    )
    (config_package / "sample_configs" / "recipe_test" / "recipe_test.py").write_text(
        "from sample_configs import registered\nregistered.append('recipe_test.recipe_test')\n"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cosmos_framework.configs.base.config import import_all_modules_from_package; "
            "import_all_modules_from_package('sample_configs'); "
            "from sample_configs import registered; "
            "import json; from pathlib import Path; "
            "Path('registered.json').write_text(json.dumps(sorted(registered)))",
        ],
        cwd=config_package,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads((config_package / "registered.json").read_text()) == [
        "recipe",
        "recipe_test.recipe",
        "recipe_test.recipe_test",
        "test_recipe",
    ]


# depends on the monorepo import root (projects.cosmos3)
