# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Importing a script module leaves the importing program's console alone; running it keeps the quiet console."""

import os
import subprocess
import sys

import pytest

SCRIPT_MODULES = [
    pytest.param("cosmos_framework.scripts.export_schemas", id="inference.common.init"),
    pytest.param("cosmos_framework.tools.export.export_schemas", id="runtime.launch.script_init"),
]
WRAPPER_MODULES = [
    "cosmos_framework.scripts.export_config_store",
    "cosmos_framework.scripts.export_model",
    "cosmos_framework.scripts.convert_model_to_dcp",
    "cosmos_framework.scripts.convert_model_to_diffusers",
    "cosmos_framework.scripts._train",
]
PROBES = ("probe-stdlib", "probe-warning", "probe-loguru")

CALLER_SETUP = """
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
loguru.logger.remove()
loguru.logger.add(sys.stdout, format="{message}")
"""
NAMED_LOGGER_SETUP = """
logging.getLogger("myapp").addHandler(logging.StreamHandler(sys.stdout))
logging.getLogger("myapp").setLevel(logging.INFO)
loguru.logger.remove()
loguru.logger.add(sys.stdout, format="{message}")
"""
IMPORT_SCENARIOS = {
    "configured-before-import": CALLER_SETUP + "import MODULE\n",
    "configured-after-import": "import MODULE\n" + CALLER_SETUP,
    "named-logger-only": NAMED_LOGGER_SETUP + "import MODULE\n",
}
CALLER_EMITS = """
logging.getLogger("myapp").info("probe-stdlib")
warnings.warn("probe-warning")
loguru.logger.info("probe-loguru")
"""
RUN_AS_MAIN = """
sys.argv = ["MODULE", "--help"]
try:
    runpy.run_module("MODULE", run_name="__main__", alter_sys=True)
except SystemExit:
    pass
logging.getLogger("thirdparty").warning("probe-stdlib")
warnings.warn("probe-warning")
loguru.logger.warning("probe-loguru")
"""


def _run(code: str, module: str, *, verbose: bool, extra_env: dict[str, str] | None = None) -> str:
    env = {key: value for key, value in os.environ.items() if key not in ("COSMOS_INTERNAL", "PYTHONWARNINGS")}
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    env["COSMOS_VERBOSE"] = "1" if verbose else "0"
    env.update(extra_env or {})
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import logging, runpy, sys, warnings\nimport loguru\n" + code.replace("MODULE", module),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    return result.stdout


def _probe_counts(code: str, module: str, *, verbose: bool) -> dict[str, int]:
    output = _run(code, module, verbose=verbose)
    return {probe: output.count(probe) for probe in PROBES}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("module", SCRIPT_MODULES)
@pytest.mark.parametrize("scenario", list(IMPORT_SCENARIOS))
def test_import_leaves_caller_console_alone(module: str, scenario: str) -> None:
    counts = _probe_counts(IMPORT_SCENARIOS[scenario] + CALLER_EMITS, module, verbose=False)
    assert counts == {probe: 1 for probe in PROBES}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("module", SCRIPT_MODULES)
@pytest.mark.parametrize("verbose", [False, True], ids=["quiet", "verbose"])
def test_run_as_main_hides_other_libraries_output_unless_verbose(module: str, verbose: bool) -> None:
    counts = _probe_counts(RUN_AS_MAIN, module, verbose=verbose)
    assert counts == {probe: int(verbose) for probe in PROBES}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("module", SCRIPT_MODULES + WRAPPER_MODULES)
@pytest.mark.parametrize("verbose", [False, True], ids=["quiet", "verbose"])
def test_run_as_main_hides_warnings_raised_during_startup_unless_verbose(module: str, verbose: bool, tmp_path) -> None:
    """transformers warns about TRANSFORMERS_CACHE when init_script's seeding first imports it."""
    output = _run(RUN_AS_MAIN, module, verbose=verbose, extra_env={"TRANSFORMERS_CACHE": str(tmp_path)})
    assert ("TRANSFORMERS_CACHE" in output) == verbose
