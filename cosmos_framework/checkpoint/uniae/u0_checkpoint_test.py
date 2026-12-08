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

"""Tests for complete Unified step-zero checkpoint materialization."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from cosmos_framework.checkpoint.uniae.u0_checkpoint import (
    U0_CHECKPOINT_FORMAT,
    U0_MANIFEST_FORMAT,
    U0WarmStartContract,
    _write_torch_temporary,
    assert_regular_parameters_match_ema,
    extract_regular_source_state,
    load_regular_warm_start,
    manifest_path_for_checkpoint,
    materialize_derived_u0_checkpoint,
    materialize_u0_checkpoint,
    sha256_file,
    validate_completed_u0_package,
    validate_u0_checkpoint_payload,
)
from cosmos_framework.compatibility.legacy.uniae_u0_identities import (
    UNIAE_U0_EXPERIMENT_MODULE_PREFIXES,
)
from cosmos_framework.trainer.optimization.ema import EMAModelTracker

pytestmark = [pytest.mark.L0]


class _ToyUnifiedModel(nn.Module):
    """Small model with the same shared/fresh/EMA key topology as Unified."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Module()
        self.network.encoder = nn.Linear(3, 4, bias=False)
        self.network.decoder = nn.Linear(4, 3, bias=False)
        self.network.proj = nn.Linear(4, 2, bias=False)
        self.network.text_decoder_wrapper = nn.Linear(4, 5, bias=False)
        self.ema = EMAModelTracker(self, beta=0.9999).to(dtype=torch.float32)


def _contract() -> U0WarmStartContract:
    """Return the representative S1-to-Unified key contract."""
    return U0WarmStartContract(
        source_model_state_key="model",
        source_model_namespace="regular",
        allowed_fresh_model_key_prefixes=("network.text_decoder_wrapper.",),
        required_loaded_model_key_prefixes=("network.encoder.", "network.decoder.", "network.proj."),
    )


def _source_regular_state(model: _ToyUnifiedModel) -> dict[str, torch.Tensor]:
    """Return an S1-shaped regular state with no Unified-only projector."""
    target_state = model.state_dict()
    source_state: dict[str, torch.Tensor] = {}
    for key, value in target_state.items():
        if key.startswith(("ema.", "network.text_decoder_wrapper.")):
            continue
        source_state[key] = torch.full_like(value, 7.0)  # [...]
    return source_state


def test_torch_temporary_serialization_is_independent_of_randomized_path(tmp_path: Path) -> None:
    """Identical U0 payloads must produce identical package bytes across hidden temporary names."""
    payload = {
        "model": {"weight": torch.arange(16, dtype=torch.float32)},  # [16]
        "u0_metadata": {"source_git_commit": "a" * 40},
    }

    first_path = _write_torch_temporary(tmp_path / "u0.pt", payload)
    second_path = _write_torch_temporary(tmp_path / "u0.pt", payload)

    assert first_path != second_path
    assert first_path.read_bytes() == second_path.read_bytes()
    assert sha256_file(first_path) == sha256_file(second_path)


def test_extract_regular_source_state_selects_regular_namespace() -> None:
    """Embedded source EMA must never silently become the selected S1 weights."""
    model = _ToyUnifiedModel()
    source_regular = _source_regular_state(model)
    source_ema = torch.full_like(model.network.encoder.weight, 11.0)  # [4,3]
    extracted, ignored_ema = extract_regular_source_state(
        {"model": {**source_regular, "ema.network-encoder-weight": source_ema}},
        _contract(),
    )
    assert set(extracted) == set(source_regular)
    assert ignored_ema == ("ema.network-encoder-weight",)


def test_warm_start_loads_shared_state_and_copies_complete_ema() -> None:
    """Loaded and newly initialized regular parameters must both seed U0 EMA."""
    torch.manual_seed(17)
    model = _ToyUnifiedModel()
    fresh_projector = model.network.text_decoder_wrapper.weight.detach().clone()  # [5,4]
    report = load_regular_warm_start(model, _source_regular_state(model), contract=_contract())

    assert report.loaded_regular_key_count == 3
    assert report.fresh_regular_keys == ("network.text_decoder_wrapper.weight",)
    torch.testing.assert_close(model.network.encoder.weight, torch.full((4, 3), 7.0))  # [4,3]
    torch.testing.assert_close(model.network.text_decoder_wrapper.weight, fresh_projector)  # [5,4]
    assert assert_regular_parameters_match_ema(model) == 4


def test_warm_start_rejects_shared_shape_mismatch() -> None:
    """A present narrow/shared tensor must fail instead of remaining freshly initialized."""
    model = _ToyUnifiedModel()
    source_state = _source_regular_state(model)
    source_state["network.proj.weight"] = torch.zeros(3, 4)  # [3,4]
    with pytest.raises(RuntimeError, match="shape-incompatible"):
        load_regular_warm_start(model, source_state, contract=_contract())


def test_warm_start_rejects_missing_shared_key() -> None:
    """Only complete Unified-only prefixes may be absent from S1."""
    model = _ToyUnifiedModel()
    source_state = _source_regular_state(model)
    del source_state["network.decoder.weight"]
    with pytest.raises(RuntimeError, match="non-allowlisted"):
        load_regular_warm_start(model, source_state, contract=_contract())


def test_materialized_u0_is_complete_strict_and_content_bound(tmp_path: Path) -> None:
    """The retained package must strictly reload and hash every model/EMA tensor."""
    torch.manual_seed(23)
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-original.pt"
    manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=output_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=23,
        experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )

    manifest_path = manifest_path_for_checkpoint(output_path)
    payload = torch.load(output_path, map_location="cpu", weights_only=True)
    assert manifest["format"] == U0_MANIFEST_FORMAT
    assert payload["u0_metadata"]["format"] == U0_CHECKPOINT_FORMAT
    assert payload["u0_metadata"]["source_model_namespace"] == "regular"
    assert set(payload) == {"model", "u0_metadata"}
    assert "optimizer" not in payload
    assert "scheduler" not in payload
    assert "iteration" not in payload
    assert manifest["checkpoint_sha256"] == sha256_file(output_path)
    assert manifest["metadata"]["model_state_sha256"] == payload["u0_metadata"]["model_state_sha256"]
    assert set(manifest["tensor_hashes"]) == set(payload["model"])
    assert manifest_path.is_file()
    persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_u0_checkpoint_payload(payload, persisted_manifest)


def test_completed_u0_package_remains_valid_after_local_relocation(tmp_path: Path) -> None:
    """A byte-identical package copied into another user's cache must retain its content identity."""
    model = _ToyUnifiedModel()
    original_path = tmp_path / "author-cache" / "u0-original.pt"
    manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=original_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=23,
        experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )
    relocated_path = tmp_path / "reviewer-cache" / original_path.name
    relocated_path.parent.mkdir(parents=True)
    relocated_path.write_bytes(original_path.read_bytes())
    relocated_manifest_path = manifest_path_for_checkpoint(relocated_path)
    relocated_manifest_path.write_bytes(manifest_path_for_checkpoint(original_path).read_bytes())

    validated = validate_completed_u0_package(
        relocated_path,
        expected_checkpoint_sha256=manifest["checkpoint_sha256"],
        expected_metadata={"model_state_sha256": manifest["metadata"]["model_state_sha256"]},
    )

    assert Path(validated["checkpoint_path"]) == original_path
    assert relocated_path.resolve() != original_path.resolve()


def test_completed_u0_package_accepts_canonical_uniae_module_move(tmp_path: Path) -> None:
    """An immutable pre-move U0 package must load from its canonical new module path."""
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-pre-move.pt"
    legacy_module = (
        UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["legacy"]
        + "uniae_s3_siglip2_so400m_singledec_l48_textdec_nemotron2b_unified_32node_gcp"
    )
    current_module = (
        UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"]
        + "uniae_s3_siglip2_so400m_singledec_l48_textdec_nemotron2b_unified_32node_gcp"
    )
    manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=output_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=23,
        experiment_module=legacy_module,
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )

    validated = validate_completed_u0_package(
        output_path,
        expected_checkpoint_sha256=manifest["checkpoint_sha256"],
        expected_metadata={"experiment_module": current_module},
    )

    assert validated["metadata"]["experiment_module"] == legacy_module


def test_completed_u0_package_rejects_unrelated_legacy_module(tmp_path: Path) -> None:
    """The package move exception must not become suffix or namespace matching."""
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-unrelated.pt"
    legacy_module = UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["legacy"] + "unified_a"
    manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=output_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=23,
        experiment_module=legacy_module,
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )

    with pytest.raises(RuntimeError, match="metadata mismatch"):
        validate_completed_u0_package(
            output_path,
            expected_checkpoint_sha256=manifest["checkpoint_sha256"],
            expected_metadata={"experiment_module": UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified_b"},
        )


def test_derived_u0_records_and_enforces_exact_changed_tensor_set(tmp_path: Path) -> None:
    """A schema-preserving derivation must bind its source and exact regular/EMA changes."""
    model = _ToyUnifiedModel()
    source_path = tmp_path / "u0-original.pt"
    source_manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=source_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=29,
        experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )
    source_payload = torch.load(source_path, map_location="cpu", weights_only=True)
    transformed_state = dict(source_payload["model"])
    regular_key = "network.encoder.weight"
    ema_key = "ema.network-encoder-weight"
    transformed_regular = transformed_state[regular_key].clone()  # [4,3]
    transformed_regular[0, 0] += 1
    transformed_state[regular_key] = transformed_regular
    transformed_state[ema_key] = transformed_regular.to(torch.float32)  # [4,3]

    output_path = tmp_path / "u0-derived.pt"
    manifest = materialize_derived_u0_checkpoint(
        source_path,
        source_manifest,
        source_payload,
        transformed_state,
        output_path=output_path,
        transformed_tensor_keys=(regular_key, ema_key),
        transform_name="test_transform",
        transform_parameters={"target": [0, 0]},
        derivation_source_git_commit="e" * 40,
        derivation_container_identity="sha256:" + "f" * 64,
    )

    derivation = manifest["metadata"]["derivation"]
    assert derivation["source_checkpoint_sha256"] == source_manifest["checkpoint_sha256"]
    assert derivation["source_model_state_sha256"] == source_manifest["metadata"]["model_state_sha256"]
    assert derivation["transformed_tensor_keys"] == sorted((regular_key, ema_key))
    validated = validate_completed_u0_package(
        output_path,
        expected_checkpoint_sha256=manifest["checkpoint_sha256"],
        expected_metadata={
            "derivation": {
                "format": derivation["format"],
                "source_checkpoint_sha256": derivation["source_checkpoint_sha256"],
            }
        },
    )
    assert validated["metadata"]["derivation"]["source_checkpoint_path"] == str(source_path)


def test_derived_u0_rejects_undeclared_tensor_change(tmp_path: Path) -> None:
    """A transform cannot publish when its actual changed tensors exceed its declaration."""
    model = _ToyUnifiedModel()
    source_path = tmp_path / "u0-original.pt"
    source_manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=source_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=31,
        experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )
    source_payload = torch.load(source_path, map_location="cpu", weights_only=True)
    transformed_state = dict(source_payload["model"])
    regular_key = "network.encoder.weight"
    ema_key = "ema.network-encoder-weight"
    transformed_regular = transformed_state[regular_key].clone()  # [4,3]
    transformed_regular[0, 0] += 1
    transformed_state[regular_key] = transformed_regular
    transformed_state[ema_key] = transformed_regular.to(torch.float32)  # [4,3]

    with pytest.raises(RuntimeError, match="changed-tensor evidence differs"):
        materialize_derived_u0_checkpoint(
            source_path,
            source_manifest,
            source_payload,
            transformed_state,
            output_path=tmp_path / "u0-derived.pt",
            transformed_tensor_keys=(regular_key,),
            transform_name="test_transform",
            transform_parameters={"target": [0, 0]},
            derivation_source_git_commit="e" * 40,
            derivation_container_identity="sha256:" + "f" * 64,
        )

    assert not (tmp_path / "u0-derived.pt").exists()


def test_materialization_refuses_to_replace_existing_artifact(tmp_path: Path) -> None:
    """U0 publication must be immutable and idempotency must fail closed."""
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-original.pt"
    output_path.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        materialize_u0_checkpoint(
            model,
            _source_regular_state(model),
            output_path=output_path,
            contract=_contract(),
            source_checkpoint_path="/immutable/example-tokenizer.pt",
            source_checkpoint_sha256="a" * 64,
            initialization_seed=23,
            experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
            text_decoder_snapshot_revision="b" * 40,
            source_git_commit="c" * 40,
            container_identity="nvcr.io/example@sha256:" + "d" * 64,
        )


def test_materialization_removes_incomplete_package_after_verification_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed manifest/verification phase must not strand a loadable-looking U0."""
    from cosmos_framework.checkpoint.uniae import u0_checkpoint as u0_utils

    def _fail_manifest(_path: Path, _payload: object) -> None:
        raise RuntimeError("injected manifest failure")

    monkeypatch.setattr(u0_utils, "_write_json_temporary", _fail_manifest)
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-original.pt"
    with pytest.raises(RuntimeError, match="injected manifest failure"):
        materialize_u0_checkpoint(
            model,
            _source_regular_state(model),
            output_path=output_path,
            contract=_contract(),
            source_checkpoint_path="/immutable/example-tokenizer.pt",
            source_checkpoint_sha256="a" * 64,
            initialization_seed=23,
            experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
            text_decoder_snapshot_revision="b" * 40,
            source_git_commit="c" * 40,
            container_identity="nvcr.io/example@sha256:" + "d" * 64,
        )

    assert not output_path.exists()
    assert not manifest_path_for_checkpoint(output_path).exists()


def test_checkpoint_stays_hidden_during_strict_reload_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict-reload failure must occur before a final checkpoint path is published."""
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-original.pt"
    original_load_state_dict = model.load_state_dict

    def _fail_strict_reload(state_dict: dict[str, torch.Tensor], strict: bool = True) -> object:
        if strict:
            assert not output_path.exists()
            assert not manifest_path_for_checkpoint(output_path).exists()
            raise RuntimeError("injected strict reload failure")
        return original_load_state_dict(state_dict, strict=strict)

    monkeypatch.setattr(model, "load_state_dict", _fail_strict_reload)
    with pytest.raises(RuntimeError, match="injected strict reload failure"):
        materialize_u0_checkpoint(
            model,
            _source_regular_state(model),
            output_path=output_path,
            contract=_contract(),
            source_checkpoint_path="/immutable/example-tokenizer.pt",
            source_checkpoint_sha256="a" * 64,
            initialization_seed=23,
            experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
            text_decoder_snapshot_revision="b" * 40,
            source_git_commit="c" * 40,
            container_identity="nvcr.io/example@sha256:" + "d" * 64,
        )

    assert not output_path.exists()
    assert not manifest_path_for_checkpoint(output_path).exists()


def test_materialization_never_removes_a_preexisting_manifest(tmp_path: Path) -> None:
    """Library-level preflight must preserve evidence owned by an earlier invocation."""
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-original.pt"
    manifest_path = manifest_path_for_checkpoint(output_path)
    original_manifest = b"prior immutable evidence\n"
    manifest_path.write_bytes(original_manifest)

    with pytest.raises(FileExistsError, match="existing U0 artifact package"):
        materialize_u0_checkpoint(
            model,
            _source_regular_state(model),
            output_path=output_path,
            contract=_contract(),
            source_checkpoint_path="/immutable/example-tokenizer.pt",
            source_checkpoint_sha256="a" * 64,
            initialization_seed=23,
            experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
            text_decoder_snapshot_revision="b" * 40,
            source_git_commit="c" * 40,
            container_identity="nvcr.io/example@sha256:" + "d" * 64,
        )

    assert not output_path.exists()
    assert manifest_path.read_bytes() == original_manifest


def test_completed_package_validation_rejects_manifest_digest_and_metadata_drift(tmp_path: Path) -> None:
    """The runtime-facing validator must bind file bytes and declared provenance."""
    model = _ToyUnifiedModel()
    output_path = tmp_path / "u0-original.pt"
    manifest = materialize_u0_checkpoint(
        model,
        _source_regular_state(model),
        output_path=output_path,
        contract=_contract(),
        source_checkpoint_path="/immutable/example-tokenizer.pt",
        source_checkpoint_sha256="a" * 64,
        initialization_seed=23,
        experiment_module=UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
        text_decoder_snapshot_revision="b" * 40,
        source_git_commit="c" * 40,
        container_identity="nvcr.io/example@sha256:" + "d" * 64,
    )
    expected_metadata = {
        "format": U0_CHECKPOINT_FORMAT,
        "initialization_seed": 23,
        "text_decoder_snapshot_revision": "b" * 40,
    }
    validated = validate_completed_u0_package(
        output_path,
        expected_checkpoint_sha256=manifest["checkpoint_sha256"],
        expected_metadata=expected_metadata,
    )
    assert validated["checkpoint_sha256"] == manifest["checkpoint_sha256"]
    assert validated["metadata"]["model_state_sha256"] == manifest["metadata"]["model_state_sha256"]

    manifest_path = manifest_path_for_checkpoint(output_path)
    mutated_manifest = dict(manifest)
    mutated_manifest["checkpoint_sha256"] = "e" * 64
    manifest_path.write_text(json.dumps(mutated_manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="production-pinned digest"):
        validate_completed_u0_package(
            output_path,
            expected_checkpoint_sha256=manifest["checkpoint_sha256"],
            expected_metadata=expected_metadata,
        )

    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="metadata mismatch"):
        validate_completed_u0_package(
            output_path,
            expected_checkpoint_sha256=manifest["checkpoint_sha256"],
            expected_metadata={**expected_metadata, "initialization_seed": 24},
        )
