# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest

from cosmos_framework.runtime.launch.cluster_env import ClusterEnvInfo, get_cluster_env, get_ngc_env, get_slurm_env

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]


@pytest.fixture
def cluster_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGC_JOB_ID", "1234")
    monkeypatch.setenv("NGC_EXTRA_SETTING", "ngc-extra")
    monkeypatch.setenv("SLURM_JOBID", "5678")
    monkeypatch.setenv("SLURM_EXTRA_SETTING", "slurm-extra")
    monkeypatch.setenv("COSMOS_UNRELATED_SETTING", "unrelated")


@pytest.mark.parametrize("get_env", [get_ngc_env, get_slurm_env])
def test_all_level_returns_the_whole_environment(cluster_env: None, get_env) -> None:
    env = get_env(ClusterEnvInfo.ALL)

    assert env["NGC_JOB_ID"] == "1234"
    assert env["SLURM_JOBID"] == "5678"
    assert env["COSMOS_UNRELATED_SETTING"] == "unrelated"


def test_basic_and_detailed_levels_filter_by_prefix(cluster_env: None) -> None:
    assert get_ngc_env(ClusterEnvInfo.BASIC) == {"NGC_JOB_ID": "1234"}
    detailed = get_ngc_env(ClusterEnvInfo.DETAILED)
    assert detailed["NGC_EXTRA_SETTING"] == "ngc-extra"
    assert "SLURM_JOBID" not in detailed

    assert get_slurm_env(ClusterEnvInfo.BASIC) == {"SLURM_JOBID": "5678"}
    detailed = get_slurm_env(ClusterEnvInfo.DETAILED)
    assert detailed["SLURM_EXTRA_SETTING"] == "slurm-extra"
    assert "NGC_JOB_ID" not in detailed


def test_cluster_env_merges_ngc_and_slurm(cluster_env: None) -> None:
    env = get_cluster_env(ClusterEnvInfo.DETAILED)

    assert env["NGC_EXTRA_SETTING"] == "ngc-extra"
    assert env["SLURM_EXTRA_SETTING"] == "slurm-extra"
    assert "COSMOS_UNRELATED_SETTING" not in env
    assert "PWD" in env
