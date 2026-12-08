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

"""Unit tests for HFExportCallback.

These tests run without GPUs or distributed state by mocking:
- VLMModel and its weight_mapper / hf_config / model_name_or_path attributes
- DTensor (the callback is exercised in single-rank mode so full_tensor() is not called)
- The injected ``self.config`` (normally set by the Callback base-class machinery)

L0 tests exercise pure Python logic (sharding, manifest, file I/O).
"""

import json
import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from cosmos_framework.callbacks.hf_export import HFExportCallback
from cosmos_framework.checkpoint.formats.huggingface import _upload_folder_to_s3

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vlm_model(params: dict[str, torch.Tensor]):
    """Return a fake VLMModel-like object matching Phase 2+ structure.

    Phase 2+ VLMModel:
      model.model       → HFModel wrapper
      model.model.model → underlying HF transformer (named_parameters here)
      model.hf_config   → HF config object
      model.model_name_or_path → local path string
    """
    from cosmos_framework.trainer.pipelines.reasoner.pipeline import (
        ReasonerPipeline as VLMModel,  # noqa: F401 (import for isinstance)
    )

    inner = MagicMock()
    inner.named_parameters.return_value = list(params.items())

    hf_model = MagicMock()
    hf_model.model = inner

    model = MagicMock(spec=VLMModel)
    model.model = hf_model
    model.hf_config = MagicMock()
    model.hf_config.save_pretrained = MagicMock()
    model.model_name_or_path = ""  # empty → tokenizer skipped
    return model


def _make_callback(tmp_path: str, export_every_n: int = 1):
    """Return an HFExportCallback with a fake injected config."""
    cb = HFExportCallback(dtype="float32")
    cb.config = SimpleNamespace(
        job=SimpleNamespace(path_local=tmp_path, path="job/path"),
        checkpoint=SimpleNamespace(
            hf_export=SimpleNamespace(
                enabled=True,
                export_every_n=export_every_n,
                hf_repo_id=None,
                upload_to_object_store=SimpleNamespace(enabled=False),
            )
        ),
    )
    return cb


@pytest.mark.L0
@pytest.mark.CPU
def test_upload_folder_uses_backend_local_file_copy(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    local_file = source / "config.json"
    local_file.write_text("{}")
    backend = MagicMock()

    with patch("cosmos_framework.runtime.io.easy_io.get_file_backend", return_value=backend):
        _upload_folder_to_s3(str(source), "bucket", "prefix", "credentials.secret")

    backend.copyfile_from_local.assert_called_once_with(
        str(local_file),
        "s3://bucket/prefix/config.json",
    )
    backend.put.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _gather_weights
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_gather_weights_single_shard():
    """All tensors fit in one shard; manifest maps every name to 00000.safetensors."""
    params = {
        "weight_a": torch.randn(4, 4),
        "weight_b": torch.randn(2, 8),
    }
    model = _make_vlm_model(params)
    cb = HFExportCallback(dtype="float32")

    cpu_chunks, manifest, total_size = cb._gather_weights(model)

    assert len(cpu_chunks) == 1
    chunk = cpu_chunks[0]
    assert set(chunk.keys()) == {"weight_a", "weight_b"}
    assert manifest == {"weight_a": "00000.safetensors", "weight_b": "00000.safetensors"}
    expected_total = sum(t.element_size() * t.numel() for t in params.values())
    assert total_size == expected_total


@pytest.mark.L0
@pytest.mark.CPU
def test_gather_weights_shard_boundary():
    """A tensor that would overflow the current shard triggers a flush to a new shard."""
    cb = HFExportCallback(dtype="float32")
    # Set a tiny shard cap so the second tensor spills into shard 1.
    cb._MAX_SHARD_BYTES = 64  # 16 float32 values = 64 bytes

    params = {
        "w0": torch.randn(4, 4),  # 64 bytes — fills shard 0 exactly
        "w1": torch.randn(1, 1),  # 4 bytes — must go into shard 1
    }
    model = _make_vlm_model(params)

    cpu_chunks, manifest, total_size = cb._gather_weights(model)

    assert len(cpu_chunks) == 2
    assert manifest["w0"] == "00000.safetensors"
    assert manifest["w1"] == "00001.safetensors"
    assert total_size == 64 + 4


@pytest.mark.L0
@pytest.mark.CPU
def test_gather_weights_strips_wrapper_prefixes():
    """torch.compile / gradient-checkpointing wrapper prefixes must be removed from keys."""
    params = {
        "_orig_mod.weight_a": torch.randn(4, 4),
        "_checkpoint_wrapped_module._orig_mod.weight_b": torch.randn(2, 8),
    }
    model = _make_vlm_model(params)
    cb = HFExportCallback(dtype="float32")

    cpu_chunks, manifest, total_size = cb._gather_weights(model)

    assert len(cpu_chunks) == 1
    chunk = cpu_chunks[0]
    # Wrapper prefixes stripped → HF-native keys.
    assert set(chunk.keys()) == {"weight_a", "weight_b"}
    assert manifest == {"weight_a": "00000.safetensors", "weight_b": "00000.safetensors"}


@pytest.mark.L0
@pytest.mark.CPU
def test_gather_weights_exports_output_first_experts_in_hf_layout():
    """Native experts store [E,2F,H] / [E,H,F]; the export must hold HF's [E,H,2F] / [E,F,H]."""
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import NativeMoEExperts

    num_experts, hidden, intermediate = 4, 8, 6
    network = torch.nn.Module()
    network.experts = NativeMoEExperts(hidden, intermediate, num_experts, top_k=2)
    network.experts.init_weights(torch.device("cpu"))
    network.dense = torch.nn.Linear(hidden, hidden)
    model = _make_vlm_model({})
    model.model.model = network
    cb = HFExportCallback(dtype="float32")

    cpu_chunks, _, _ = cb._gather_weights(model)

    chunk = cpu_chunks[0]
    assert chunk["experts.gate_up_proj"].shape == (num_experts, hidden, 2 * intermediate)
    assert chunk["experts.down_proj"].shape == (num_experts, intermediate, hidden)
    expected = {
        "experts.gate_up_proj": network.experts.gate_up_proj.mT,
        "experts.down_proj": network.experts.down_proj.mT,
        "dense.weight": network.dense.weight,
    }
    for name in expected:
        assert chunk[name].is_contiguous()  # safetensors refuses non-contiguous tensors
        torch.testing.assert_close(chunk[name], expected[name], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Tests: _do_save_and_upload (file I/O)
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_save_writes_safetensors_and_index(tmp_path):
    """Verify shard files and model.safetensors.index.json are written correctly."""
    pytest.importorskip("safetensors")

    params = {"weight_a": torch.randn(3, 3)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, "", output_dir, 1)

    # Shard file exists and is loadable.
    from safetensors.torch import load_file

    shard_path = os.path.join(output_dir, "00000.safetensors")
    assert os.path.isfile(shard_path)
    loaded = load_file(shard_path)
    assert "weight_a" in loaded
    assert loaded["weight_a"].shape == (3, 3)

    # Index JSON is correct.
    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    with open(index_path) as fh:
        index = json.load(fh)
    assert index["weight_map"]["weight_a"] == "00000.safetensors"
    assert index["metadata"]["total_size"] == total_size

    # HF config was saved.
    model.hf_config.save_pretrained.assert_called_once_with(output_dir)


@pytest.mark.L0
@pytest.mark.CPU
def test_save_frees_chunks_after_write(tmp_path):
    """Each cpu_chunks[i] should be cleared (empty dict) after _do_save_and_upload."""
    pytest.importorskip("safetensors")

    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, "", output_dir, 1)

    assert all(chunk == {} for chunk in cpu_chunks), "chunks should be cleared after writing"


# ---------------------------------------------------------------------------
# Tests: on_save_checkpoint (top-level hook, sync part)
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_on_save_checkpoint_skips_when_disabled(tmp_path):
    """Callback must be a no-op when hf_export.enabled=False."""
    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))
    cb.config.checkpoint.hf_export.enabled = False

    cb.on_save_checkpoint_start(model, iteration=1)
    cb.on_save_checkpoint(model, state_dict={})

    # No thread should have been spawned.
    assert cb._export_thread is None


@pytest.mark.L0
@pytest.mark.CPU
def test_on_save_checkpoint_skips_non_vlmmodel(tmp_path):
    """Callback logs a warning and returns when model is not VLMModel."""
    cb = _make_callback(str(tmp_path))
    cb.on_save_checkpoint_start(MagicMock(), iteration=1)
    cb.on_save_checkpoint(MagicMock(), state_dict={})  # not VLMModel
    assert cb._export_thread is None


@pytest.mark.L0
@pytest.mark.CPU
def test_on_save_checkpoint_skips_list_model(tmp_path):
    """When called with a list (old vlm/train.py path), callback warns and skips."""
    cb = _make_callback(str(tmp_path))
    cb.on_save_checkpoint_start([], iteration=1)
    cb.on_save_checkpoint([], state_dict={})
    assert cb._export_thread is None


@pytest.mark.L0
@pytest.mark.CPU
def test_export_every_n_skips_non_matching_iterations(tmp_path):
    """With export_every_n=5, only iterations 0, 5, 10, … trigger export."""
    pytest.importorskip("safetensors")
    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path), export_every_n=5)

    cb.on_save_checkpoint_start(model, iteration=3)
    cb.on_save_checkpoint(model, state_dict={})
    assert cb._export_thread is None  # iter 3 is not divisible by 5


# ---------------------------------------------------------------------------
# Tests: worker exception propagation
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_exception_raised_on_next_checkpoint(tmp_path):
    """An exception in the background worker is re-raised on the next on_save_checkpoint."""
    pytest.importorskip("safetensors")
    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    # Inject a pre-existing worker exception (simulates a failed previous export).
    cb._worker_exception = ValueError("disk full")
    # Plant a finished (joined) thread so the code reaches the exception check.
    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    cb._export_thread = finished

    cb.on_save_checkpoint_start(model, iteration=1)
    with pytest.raises(RuntimeError, match="disk full"):
        cb.on_save_checkpoint(model, state_dict={})


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_exception_raised_on_train_end(tmp_path):
    """An exception in the background worker is re-raised in on_train_end."""
    cb = _make_callback(str(tmp_path))
    cb._worker_exception = RuntimeError("network error")

    with pytest.raises(RuntimeError, match="network error"):
        cb.on_train_end(MagicMock(), iteration=10)


# ---------------------------------------------------------------------------
# Tests: generation_config and source-file copy
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_save_generation_config(tmp_path):
    """generation_config.save_pretrained is called when model_name_or_path is non-empty."""
    pytest.importorskip("safetensors")

    params = {"weight_a": torch.randn(3, 3)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    mock_gen_cfg = MagicMock()
    with patch("cosmos_framework.checkpoint.formats.huggingface.GenerationConfig") as mock_cls:
        mock_cls.from_pretrained.return_value = mock_gen_cfg
        cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, "/some/model/path", output_dir, 1)

    mock_cls.from_pretrained.assert_called_once_with("/some/model/path", trust_remote_code=True)
    mock_gen_cfg.save_pretrained.assert_called_once_with(output_dir)


@pytest.mark.L0
@pytest.mark.CPU
def test_save_generation_config_skipped_when_empty_path(tmp_path):
    """generation_config save is skipped (no error) when model_name_or_path is empty."""
    pytest.importorskip("safetensors")

    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)  # model_name_or_path == ""
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    with patch("cosmos_framework.checkpoint.formats.huggingface.GenerationConfig") as mock_cls:
        cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, "", output_dir, 1)
        mock_cls.from_pretrained.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_save_copies_missing_py_json_files(tmp_path):
    """Missing .py/.json files from source model dir are copied into the export dir,
    including nested subdirectory files (for trust_remote_code package layouts)."""
    pytest.importorskip("safetensors")

    source_dir = tmp_path / "source_model"
    source_dir.mkdir()
    (source_dir / "modeling_custom.py").write_text("# model code")
    (source_dir / "extra_config.json").write_text('{"key": "value"}')
    # Nested package — auto_map may reference this
    nested = source_dir / "subpkg"
    nested.mkdir()
    (nested / "attention.py").write_text("# attention")
    (nested / "vocab_config.json").write_text("{}")

    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, str(source_dir), output_dir, 1)

    assert os.path.isfile(os.path.join(output_dir, "modeling_custom.py"))
    assert os.path.isfile(os.path.join(output_dir, "extra_config.json"))
    with open(os.path.join(output_dir, "modeling_custom.py")) as fh:
        assert fh.read() == "# model code"
    # Nested files are also copied, preserving directory layout.
    assert os.path.isfile(os.path.join(output_dir, "subpkg", "attention.py"))
    assert os.path.isfile(os.path.join(output_dir, "subpkg", "vocab_config.json"))


@pytest.mark.L0
@pytest.mark.CPU
def test_save_file_copy_failure_propagates(tmp_path):
    """A copy I/O error during trust_remote_code file copy must propagate (hard failure)."""
    pytest.importorskip("safetensors")

    source_dir = tmp_path / "source_model"
    source_dir.mkdir()
    (source_dir / "modeling_custom.py").write_text("# model code")

    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    with patch(
        "cosmos_framework.checkpoint.formats.huggingface.shutil.copy2",
        side_effect=OSError("disk full"),
    ):
        with pytest.raises(OSError, match="disk full"):
            cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, str(source_dir), output_dir, 1)


@pytest.mark.L0
@pytest.mark.CPU
def test_save_does_not_recurse_into_output_dir(tmp_path):
    """Walk must not recurse into output_dir when it is inside model_name_or_path.

    This covers the scenario where training output is written inside the model repo
    (e.g., fine-tuning from a local checkout). Without the prune, the walk descends
    into prior export dirs and may copy stale files into the new export.
    """
    pytest.importorskip("safetensors")

    source_dir = tmp_path / "source_model"
    source_dir.mkdir()
    (source_dir / "modeling_custom.py").write_text("# model code")

    # Simulate a prior export dir already inside the source tree.
    prior_export = source_dir / "hf_exports" / "iter_000000000"
    prior_export.mkdir(parents=True)
    (prior_export / "modeling_custom.py").write_text("# stale copy from prior export")

    # New output_dir is also inside source_dir.
    output_dir = str(source_dir / "hf_exports" / "iter_000000001")

    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)

    cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, str(source_dir), output_dir, 1)

    # Source-root file is correctly copied.
    assert os.path.isfile(os.path.join(output_dir, "modeling_custom.py"))
    with open(os.path.join(output_dir, "modeling_custom.py")) as fh:
        assert fh.read() == "# model code", "must be from source root, not prior export"
    # Walk did not recurse into the hf_exports subtree.
    assert not os.path.isdir(os.path.join(output_dir, "hf_exports"))


@pytest.mark.L0
@pytest.mark.CPU
def test_save_does_not_overwrite_existing_files(tmp_path):
    """Existing files in the export dir are NOT overwritten by the source-model copy step."""
    pytest.importorskip("safetensors")

    source_dir = tmp_path / "source_model"
    source_dir.mkdir()
    (source_dir / "config.json").write_text('{"from": "source"}')

    params = {"w": torch.randn(2, 2)}
    model = _make_vlm_model(params)
    cb = _make_callback(str(tmp_path))

    cpu_chunks, manifest, total_size = cb._gather_weights(model)
    output_dir = str(tmp_path / "hf_exports" / "iter_000000001")

    # Pre-create config.json as if hf_config.save_pretrained already wrote it.
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as fh:
        fh.write('{"from": "hf_config"}')

    cb._do_save_and_upload(cpu_chunks, manifest, total_size, model.hf_config, str(source_dir), output_dir, 1)

    with open(os.path.join(output_dir, "config.json")) as fh:
        content = fh.read()
    assert "hf_config" in content, "existing file should not be overwritten"


# ---------------------------------------------------------------------------
# Tests: HFExportConfig validation
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_export_config_export_every_n_validation():
    """export_every_n must be >= 1; zero and negative values should raise ValueError."""
    from cosmos_framework.configs.core.config import HFExportConfig

    with pytest.raises((ValueError, Exception)):
        HFExportConfig(export_every_n=0)

    with pytest.raises((ValueError, Exception)):
        HFExportConfig(export_every_n=-1)

    # Valid values should not raise.
    cfg = HFExportConfig(export_every_n=1)
    assert cfg.export_every_n == 1
    cfg2 = HFExportConfig(export_every_n=10)
    assert cfg2.export_every_n == 10
