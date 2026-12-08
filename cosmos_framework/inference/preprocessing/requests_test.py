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
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.inference.preprocessing import requests as requests_module
from cosmos_framework.inference.preprocessing.omni_requests import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CHECKPOINT_NAME,
    OmniSetupOverrides,
)
from cosmos_framework.inference.preprocessing.requests import (
    CheckpointConfig,
    CheckpointOverrides,
    download_file,
    infer_experiment_from_checkpoint_path,
)

CHECKPOINTS: dict[str, CheckpointConfig] = {
    DEFAULT_CHECKPOINT_NAME: DEFAULT_CHECKPOINT,
}


def test_multiview_save_workers_is_not_configurable() -> None:
    assert "multiview_save_workers" not in OmniSetupOverrides.model_fields


def test_num_iterations_requires_benchmark():
    overrides = OmniSetupOverrides.model_construct(benchmark=False, num_iterations=2)

    with pytest.raises(ValueError, match="num_iterations > 1 requires benchmark=True"):
        overrides._build_setup()


def test_download_file(tmp_path: Path):
    download_url_1 = (
        "https://github.com/nvidia-cosmos/cosmos-dependencies/raw/refs/heads/assets/cosmos3/inputs/vision/robot_153.jpg"
    )
    file_size_1 = 279410

    download_url_2 = "https://github.com/nvidia-cosmos/cosmos-dependencies/raw/refs/heads/assets/cosmos3/inputs/vision/bus_terminal.jpg"
    file_size_2 = 1283715

    # Download file
    download_path = Path(
        download_file(
            download_url_1,
            tmp_path,
            "robot_welding",
        )
    )
    assert download_path.stat().st_size == file_size_1
    meta_path = Path(f"{download_path}.meta")
    assert json.loads(meta_path.read_text()) == {
        "url": download_url_1,
    }
    cache_path = download_path.resolve()

    # Same file should be noop
    download_path = Path(download_file(str(download_path), tmp_path, "robot_welding"))
    assert download_path.resolve() == cache_path

    # Copy file
    copy_path = Path(download_file(str(download_path), tmp_path, "robot_welding_copy"))
    assert copy_path.stat().st_size == file_size_1
    assert copy_path.resolve() == cache_path

    # Re-download should be noop
    copy_path = Path(download_file(str(download_path), tmp_path, "robot_welding_copy"))
    assert copy_path.resolve() == cache_path

    # Force re-download
    os.remove(meta_path)
    download_path = Path(download_file(download_url_1, tmp_path, "robot_welding"))
    assert download_path.resolve() != cache_path
    assert download_path.stat().st_size == file_size_1

    # Different file should overwrite
    download_path = Path(
        download_file(
            download_url_2,
            tmp_path,
            "robot_welding",
        )
    )
    assert download_path.stat().st_size == file_size_2
    assert json.loads(Path(f"{download_path}.meta").read_text()) == {
        "url": download_url_2,
    }


def test_parse_checkpoint_path(tmp_path: Path):
    # Named checkpoint
    args = CheckpointOverrides(
        checkpoint_path=DEFAULT_CHECKPOINT_NAME,
    ).build_checkpoint(checkpoints=CHECKPOINTS)
    assert args.checkpoint_type == "hf"
    assert args.experiment == ""

    # Local HF checkpoint
    hf_path = tmp_path / "hf"
    hf_path.mkdir(parents=True, exist_ok=True)
    (hf_path / "config.json").touch()
    (hf_path / "model.safetensors").touch()
    args = CheckpointOverrides(
        checkpoint_path=str(hf_path),
    ).build_checkpoint(checkpoints=CHECKPOINTS)
    assert args.checkpoint_type == "hf"
    assert args.experiment == ""

    # Local DCP checkpoint
    dcp_path = (
        tmp_path
        / "cosmos3_vfm/t2i_mot_0p6b_qwen3_vl_ablations/t2i_mot_exp000_015_qwen3_0p6b_256res_frozen_llm_lr_4e4_large_seq_no_llm_qknorm_gcp_bs8k_baseline_long_run_1e4/checkpoints/iter_000700000/model"
    )
    dcp_path.mkdir(parents=True, exist_ok=True)
    (dcp_path / ".metadata").touch()
    (dcp_path / "__0_0.distcp").touch()
    args = CheckpointOverrides(
        checkpoint_path=str(dcp_path),
    ).build_checkpoint(checkpoints=CHECKPOINTS)
    assert args.checkpoint_type == "dcp"
    assert (
        args.experiment
        == "t2i_mot_exp000_015_qwen3_0p6b_256res_frozen_llm_lr_4e4_large_seq_no_llm_qknorm_gcp_bs8k_baseline_long_run_1e4"
    )

    # S3 DCP checkpoint
    args = CheckpointOverrides(
        checkpoint_path=f"s3://bucket/cosmos3_vfm/t2i_mot_0p6b_qwen3_vl_ablations/t2i_mot_exp000_015_qwen3_0p6b_256res_frozen_llm_lr_4e4_large_seq_no_llm_qknorm_gcp_bs8k_baseline_long_run_1e4/checkpoints/iter_000700000/model",
    ).build_checkpoint(checkpoints=CHECKPOINTS)
    assert args.checkpoint_type == "dcp"
    assert (
        args.experiment
        == "t2i_mot_exp000_015_qwen3_0p6b_256res_frozen_llm_lr_4e4_large_seq_no_llm_qknorm_gcp_bs8k_baseline_long_run_1e4"
    )
    assert args.config_file == "projects/cosmos3/cosmos3/configs/base/config.py"


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("url", "token_bearing"),
    [
        ("https://huggingface.co/datasets/example/x/resolve/main/a.png", True),
        ("https://HuggingFace.co/example/x/blob/main/a.png", True),
        ("https://cdn-lfs.huggingface.co/repos/a.png", True),
        ("https://huggingface.co.attacker.example/a.png", False),
        ("https://attacker.example/huggingface.co/a.png", False),
        ("https://attacker.example/a.png?mirror=huggingface.co", False),
        ("https://nothuggingface.co/a.png", False),
        ("https://user@attacker.example:443/huggingface.co", False),
        ("http://huggingface.co/example/x/resolve/main/a.png", False),
        ("s3://bucket/huggingface.co/a.png", False),
    ],
)
def test_only_an_https_url_of_the_huggingface_host_is_token_bearing(url: str, token_bearing: bool) -> None:
    assert requests_module._is_huggingface_url(url) is token_bearing


@pytest.mark.L0
@pytest.mark.CPU
def test_a_url_that_only_contains_the_huggingface_name_is_fetched_without_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_downloads: list[str] = []
    plain_downloads: list[str] = []
    monkeypatch.setattr(requests_module, "_download_file_hf", lambda url, path: token_downloads.append(url))

    def from_url(base_url: str) -> str:
        plain_downloads.append(base_url)
        return base_url

    stub = SimpleNamespace(store=SimpleNamespace(from_url=from_url), get=lambda store, name: [name.encode()])
    monkeypatch.setitem(sys.modules, "obstore", stub)

    requests_module._download_file_url("https://huggingface.co.attacker.example/a.png", tmp_path / "a.png")
    assert token_downloads == []
    assert plain_downloads == ["https://huggingface.co.attacker.example"]
    assert (tmp_path / "a.png").read_bytes() == b"a.png"

    requests_module._download_file_url("https://huggingface.co/example/x/resolve/main/b.png", tmp_path / "b.png")
    assert token_downloads == ["https://huggingface.co/example/x/resolve/main/b.png"]
    assert len(plain_downloads) == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_the_huggingface_token_is_not_carried_over_a_redirect_to_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, str | None] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            seen[self.path] = self.headers.get("Authorization")
            if self.path == "/first":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/second")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b"payload"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    for proxy in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(proxy, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    try:
        # the token-bearing fetch itself, pointed at a stand-in for the first host: its redirect target is not huggingface.co
        requests_module._download_file_hf(f"http://127.0.0.1:{httpd.server_address[1]}/first", tmp_path / "file")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()

    assert (tmp_path / "file").read_bytes() == b"payload"
    assert seen == {"/first": "Bearer hf_secret", "/second": None}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("checkpoint_path", "expected"),
    [
        # Training output layout
        ("/lustre/project/group/exp_a/checkpoints/iter_000700000/model", "exp_a"),
        ("s3://bucket/project/group/exp-a/checkpoints/iter_000700000/model", "exp-a"),
        ("s3://bucket/project/group/exp_a/checkpoints/iter_000700000", "exp_a"),
        # Iteration copied out of the training output
        (
            "/mbala/cosmos_dreams/sfdmd_rgbhist_chunk1_480p_from_tfdcm_iter1500_negmeta/iter_000001250/dcp",
            "sfdmd_rgbhist_chunk1_480p_from_tfdcm_iter1500_negmeta",
        ),
        ("/data/exp_a/iter_000001250/dcp/", "exp_a"),
        ("/data/exp_a/iter_000001250", "exp_a"),
        # The last iteration directory wins
        ("/data/iter_000000001/exp_a/checkpoints/iter_000000100/model", "exp_a"),
        # Not inferable
        ("/data/exp_a/model", None),
        ("/data/exp_a_iter_000001250/model", None),
        ("/checkpoints/iter_000001250/model", None),
        ("/data/exp.a/iter_000001250/model", None),
    ],
)
def test_infer_experiment_from_checkpoint_path(checkpoint_path: str, expected: str | None):
    assert infer_experiment_from_checkpoint_path(checkpoint_path) == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_build_checkpoint_infers_experiment_from_copied_iteration(tmp_path: Path):
    experiment = "sfdmd_rgbhist_chunk1_480p_from_tfdcm_iter1500_negmeta"
    dcp_path = tmp_path / experiment / "iter_000001250" / "dcp"
    dcp_path.mkdir(parents=True)
    (dcp_path / ".metadata").touch()
    (dcp_path / "__0_0.distcp").touch()

    args = CheckpointOverrides(
        checkpoint_path=str(dcp_path),
        config_file="projects/cosmos3/cosmos3/configs/simulation/config.py",
    ).build_checkpoint(checkpoints={})

    assert args.checkpoint_type == "dcp"
    assert args.checkpoint_path == str(dcp_path)
    assert args.experiment == experiment


@pytest.mark.L0
@pytest.mark.CPU
def test_build_checkpoint_explicit_experiment_skips_inference(tmp_path: Path):
    dcp_path = tmp_path / "dcp"
    dcp_path.mkdir()
    (dcp_path / ".metadata").touch()
    (dcp_path / "__0_0.distcp").touch()

    with pytest.raises(ValueError, match="Could not infer experiment"):
        CheckpointOverrides(checkpoint_path=str(dcp_path)).build_checkpoint(checkpoints={})

    args = CheckpointOverrides(checkpoint_path=str(dcp_path), experiment="exp_a").build_checkpoint(checkpoints={})
    assert args.experiment == "exp_a"


@pytest.mark.L0
@pytest.mark.CPU
def test_quantization_args_round_trip_mixed_precision_fields():
    from cosmos_framework.inference.preprocessing.requests import QuantizationOverrides

    overrides = QuantizationOverrides(
        mixed_precision_first_steps=2,
        mixed_precision_last_steps=3,
        mixed_precision_reasoner_policy="base_precision",
        mixed_precision_w8a16_cache="none",
    )
    args = overrides.build_quantization()
    assert args.mixed_precision_first_steps == 2
    assert args.mixed_precision_last_steps == 3
    assert args.mixed_precision_reasoner_policy == "base_precision"
    assert args.mixed_precision_w8a16_cache == "none"
