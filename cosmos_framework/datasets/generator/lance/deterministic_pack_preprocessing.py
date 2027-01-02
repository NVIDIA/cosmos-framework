# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fail-closed validation for immutable per-row offline-pack preprocessing."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal

from omegaconf import OmegaConf

from cosmos_framework.data.augmentors.deterministic_rng import DeterministicAugmentor
from cosmos_framework.datasets.generator.lance.offline_pack_catalog import (
    build_sample_catalog_descriptor,
)
from cosmos_framework.datasets.generator.lance.offline_pack_rollout import (
    canonical_json_sha256,
    canonicalize_rollout_value,
    chat_template_artifacts,
    model_preprocessing_artifacts,
    rollout_fingerprint,
)

# Fully qualified classes prevent an unrelated transform with the same short
# name (or an unreviewed subclass) from inheriting admission. String identities
# keep metadata validation independent of optional video-decoder dependencies.
# Add a class only after auditing its behavior and adding admission regressions.
_AugmentorPolicy = Literal["prompt", "shuffle", "video", "inactive_url", "deterministic", "system_prompt"]
_SEED_FREE_PACK_AUGMENTOR_POLICIES: dict[str, _AugmentorPolicy] = {
    "cosmos_framework.datasets.generator.augmentors.reasoner.system_prompt.SystemPromptInjection": "system_prompt",
    "cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format.PromptFormat": "prompt",
    "cosmos_framework.datasets.generator.augmentors.reasoner.shuffle_text_media_order.ShuffleTextMediaOrder": "shuffle",
    "cosmos_framework.datasets.generator.augmentors.reasoner.bytes_to_media.BytesToMedia": "video",
    "cosmos_framework.datasets.generator.augmentors.reasoner.timestamp.TimeStamp": "inactive_url",
    "cosmos_framework.datasets.generator.augmentors.reasoner.timestamp_without_end_time.TimeStampWithoutEndTime": "inactive_url",
    "cosmos_framework.datasets.generator.augmentors.reasoner.timestamp_with_subject_tracking.TimeStampWithSubjectTracking": "inactive_url",
    "cosmos_framework.datasets.generator.augmentors.reasoner.timestamp_without_augment_message.TimeStampWithoutAugmentMessage": "inactive_url",
    "cosmos_framework.datasets.generator.augmentors.reasoner.format_describe_anything.FormatDescribeAnything": "inactive_url",
    "cosmos_framework.datasets.generator.augmentors.reasoner.format_hot_fixes.FormatHotFixes": "deterministic",
    "cosmos_framework.datasets.generator.augmentors.reasoner.floating_number_format.FloatingNumberFormat": "deterministic",
    "cosmos_framework.datasets.generator.augmentors.reasoner.tokenize_data.TokenizeData": "deterministic",
    "cosmos_framework.datasets.generator.augmentors.reasoner.filter_output_key.FilterOutputKey": "deterministic",
    "cosmos_framework.datasets.generator.augmentors.reasoner.filter_seq_length.FilterSeqLength": "deterministic",
}


def _align_disabled_reasoning_prefix_mask(runtime: Any, measured: Any) -> Any:
    """Accept the explicit no-op default when MR1 omitted this optional loss mask.

    Preserve the sealed representation and all other settings. Enabling the mask
    still changes the supervision contract and requires newly measured artifacts.
    """
    if not isinstance(runtime, Mapping) or not isinstance(measured, Mapping):
        return runtime
    aligned = {key: _align_disabled_reasoning_prefix_mask(value, measured.get(key)) for key, value in runtime.items()}
    target = "cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format.PromptFormat"
    if (
        aligned.get("_target_") == measured.get("_target_")
        and aligned.get("_target_") in (target, {"python_type": target})
        and aligned.get("mask_inserted_reasoning_prefix") is False
        and "mask_inserted_reasoning_prefix" not in measured
    ):
        del aligned["mask_inserted_reasoning_prefix"]
    return aligned


# Constructor arguments added after offline-pack catalogs were first measured, with the value under which
# preprocessing stays exactly what was measured. A runtime config holding exactly that value matches a catalog
# recorded without the argument; any other value changes preprocessing and needs newly measured artifacts. List an
# argument only if the change that added it left every measured length unchanged at that value.
_NOOP_ADDED_ARGUMENTS: dict[str, dict[str, Any]] = {
    "cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format.PromptFormat": {
        "chat_template_path": None,
    },
    "cosmos_framework.datasets.generator.augmentors.reasoner.tokenize_data.TokenizeData": {
        "chat_template_path": None,
        "media_policy": "budget",
    },
    "cosmos_framework.datasets.generator.augmentors.reasoner.bytes_to_media.BytesToMedia": {
        "media_policy": "budget",
        "total_decoding_timeout": None,
        # The per-item video rule; read only when media_policy="per_item", so None leaves budget decoding as measured.
        "video_fps": None,
        "video_total_tokens": None,
        "video_max_frames": None,
        "video_min_frames": None,
        "video_min_pair_tokens": None,
    },
    # Off, the filter keeps truncated rows exactly as measured; on, rows without a training target drop.
    "cosmos_framework.datasets.generator.augmentors.reasoner.filter_seq_length.FilterSeqLength": {
        "drop_without_training_target": False,
    },
}


def _align_noop_added_arguments(runtime: Any, measured: Any) -> Any:
    """Accept added constructor arguments at their no-op values when the measured catalog predates them."""
    if not isinstance(runtime, Mapping) or not isinstance(measured, Mapping):
        return runtime
    aligned = {key: _align_noop_added_arguments(value, measured.get(key)) for key, value in runtime.items()}
    target = aligned.get("_target_")
    if target is None or target != measured.get("_target_"):
        return aligned
    for name, arguments in _NOOP_ADDED_ARGUMENTS.items():
        if target not in (name, {"python_type": name}):
            continue
        for key, value in arguments.items():
            unchanged = type(aligned.get(key)) is type(value) and aligned.get(key) == value
            if key in aligned and key not in measured and unchanged:
                del aligned[key]
    return aligned


# Constructor arguments that only change how a stage runs, never what it produces: any value matches the measured
# catalog. FFmpeg's decoder threads decode the same frames whatever their number.
_EXECUTION_ONLY_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "cosmos_framework.datasets.generator.augmentors.reasoner.bytes_to_media.BytesToMedia": (
        "num_threads",
    ),
}
# Their constructor defaults, which a resume identity uses in place of the configured values.
_EXECUTION_ONLY_DEFAULTS: dict[str, dict[str, Any]] = {
    "cosmos_framework.datasets.generator.augmentors.reasoner.bytes_to_media.BytesToMedia": {
        "num_threads": 0,
    },
}


def normalize_execution_only_arguments(config: Any) -> Any:
    """``config`` with each execution-only argument it sets replaced by the constructor default (key order kept).

    A resume identity built from it does not depend on those arguments. LazyCall fills in constructor defaults, so a
    cursor saved before a preset set one of them (such as the decoder threads) hashed the default value, and keeps
    its identity.
    """
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    if isinstance(config, Mapping):
        normalized = {key: normalize_execution_only_arguments(value) for key, value in config.items()}
        if "_target_" in normalized:
            target = canonicalize_rollout_value(normalized["_target_"])
            for name, defaults in _EXECUTION_ONLY_DEFAULTS.items():
                if target in (name, {"python_type": name}):
                    for key, default in defaults.items():
                        if key in normalized:
                            normalized[key] = default
        return normalized
    if isinstance(config, (list, tuple)):
        return [normalize_execution_only_arguments(item) for item in config]
    return config


def _align_execution_only_arguments(runtime: Any, measured: Any) -> Any:
    """Take the measured value of every execution-only argument, so changing it needs no new artifacts."""
    if not isinstance(runtime, Mapping) or not isinstance(measured, Mapping):
        return runtime
    aligned = {key: _align_execution_only_arguments(value, measured.get(key)) for key, value in runtime.items()}
    target = aligned.get("_target_")
    if target is None or target != measured.get("_target_"):
        return aligned
    for name, arguments in _EXECUTION_ONLY_ARGUMENTS.items():
        if target not in (name, {"python_type": name}):
            continue
        for key in arguments:
            if key in measured:
                aligned[key] = measured[key]
            else:
                aligned.pop(key, None)
    return aligned


def _align_local_processor_transport(runtime: Any, measured: Any, model_files: Any) -> tuple[Any, bool]:
    """Reuse transport-independent local processors only with pinned file proof.

    The reviewed factories return local processors before consulting bucket or
    credentials. Unknown factories, remote repositories and unpinned directories
    retain their exact sealed config. The caller must verify local bytes whenever
    this function aligns a changed transport field, even in metadata-only mode.
    """
    if isinstance(runtime, list) and isinstance(measured, list) and len(runtime) == len(measured):
        entries = [_align_local_processor_transport(a, b, model_files) for a, b in zip(runtime, measured, strict=True)]
        return [value for value, _ in entries], any(changed for _, changed in entries)
    if not isinstance(runtime, Mapping) or not isinstance(measured, Mapping):
        return runtime, False
    aligned: dict[str, Any] = {}
    changed = False
    for key, value in runtime.items():
        aligned[key], child_changed = _align_local_processor_transport(value, measured.get(key), model_files)
        changed |= child_changed
    target = aligned.get("_target_")
    factories = (
        "cosmos_framework.data.reasoner.processors.factory.build_processor",
        "cosmos_framework.data.reasoner.processors.factory.build_processor_lazy",
    )
    recognized = any(target == name or target == {"python_callable": name} for name in factories)
    tokenizer = aligned.get("tokenizer_type")
    pinned_path = model_files.get("path") if isinstance(model_files, Mapping) else None
    if (
        recognized
        and target == measured.get("_target_")
        and aligned.get("repository") is None
        and measured.get("repository") is None
        and isinstance(tokenizer, str)
        and tokenizer == measured.get("tokenizer_type")
        and Path(tokenizer).is_absolute()
        and isinstance(pinned_path, str)
        and Path(tokenizer).resolve() == Path(pinned_path).resolve()
        and Path(tokenizer).is_dir()
    ):
        fields = ("bucket", "credentials")
        if {key: aligned[key] for key in fields if key in aligned} != {
            key: measured[key] for key in fields if key in measured
        }:
            for key in fields:
                if key in measured:
                    aligned[key] = measured[key]
                else:
                    aligned.pop(key, None)
            changed = True
    return aligned, changed


def align_default_system_prompt_stage(runtime: Mapping[str, Any], measured: Any = None) -> Mapping[str, Any]:
    """Translate the default prompt stage to its equivalent sealed tokenizer settings."""
    name = "system_prompt_injection"
    if name not in runtime or (measured is not None and (not isinstance(measured, Mapping) or name in measured)):
        return runtime
    node = canonicalize_rollout_value(runtime[name])
    if not isinstance(node, Mapping):
        return runtime
    wrapper = "cosmos_framework.data.augmentors.deterministic_rng.DeterministicAugmentor"
    if node.get("_target_") in (wrapper, {"python_type": wrapper}):
        if set(node) - {"_target_", "augmentor", "fixed_sample_epoch"}:
            return runtime
        node = node.get("augmentor")
    target = (
        "cosmos_framework.datasets.generator.augmentors.reasoner.system_prompt.SystemPromptInjection"
    )
    if (
        isinstance(node, Mapping)
        and node.get("_target_") in (target, {"python_type": target})
        and "prob" in node
        and node["prob"] is None
        and node.get("replacement_prompt") is None
        and not set(node)
        - {
            "_target_",
            "custom_system_prompt",
            "prob",
            "policy_fingerprint",
            "replacement_prompt",
            "strip_original_system_prompt",
        }
    ):
        tokenize = "tokenize_data"
        order = list(runtime)
        if tokenize not in runtime or order.index(name) + 1 != order.index(tokenize):
            return runtime
        tokenizer = runtime[tokenize]
        if not isinstance(tokenizer, Mapping):
            return runtime
        defaults = {"custom_system_prompt": None, "strip_original_system_prompt": False}
        current = {
            "custom_system_prompt": node.get("custom_system_prompt"),
            "strip_original_system_prompt": node.get("strip_original_system_prompt", False),
        }
        if any(key in tokenizer for key in defaults):
            return runtime
        old_tokenizer = current if measured is None else measured.get(tokenize)
        if not isinstance(old_tokenizer, Mapping) or any(
            old_tokenizer.get(key, value) != current[key] for key, value in defaults.items()
        ):
            return runtime
        aligned = {key: value for key, value in runtime.items() if key != name}
        aligned[tokenize] = {**tokenizer, **{key: old_tokenizer[key] for key in defaults if key in old_tokenizer}}
        return aligned
    return runtime


def _runtime_augmentors(
    runtime: Mapping[str, Any],
    measured: Mapping[str, Any],
    model_files: Any,
    *,
    verify_model_files: bool,
    checked_models: dict[str, dict[str, Any]],
) -> Any:
    aligned, transport_changed = _align_local_processor_transport(
        _align_execution_only_arguments(
            _align_noop_added_arguments(
                _align_disabled_reasoning_prefix_mask(runtime, measured),
                measured,
            ),
            measured,
        ),
        measured,
        model_files,
    )
    if (verify_model_files or transport_changed) and isinstance(model_files, Mapping):
        model_path = str(model_files["path"])
        if model_path not in checked_models:
            checked_models[model_path] = model_preprocessing_artifacts(model_path)
        # /lustre and /scratch may name the same mounted directory on OCI.
        expected_files = {**model_files, "path": str(Path(model_path).resolve())}
        if checked_models[model_path] != expected_files:
            raise ValueError("Runtime model preprocessing files differ from the measured catalog.")
    return aligned


def validate_runtime_pack_preprocessing(
    manifest: Mapping[str, Any],
    augmentor_config: Any,
    *,
    verify_model_files: bool = False,
    allow_augmentor_mismatch: bool = False,
) -> None:
    _validate_runtime_pack_preprocessing(
        (manifest,),
        augmentor_config,
        verify_model_files=verify_model_files,
        allow_augmentor_mismatch=allow_augmentor_mismatch,
    )


def _validate_runtime_pack_preprocessing(
    manifests: Iterable[Mapping[str, Any]],
    augmentor_config: Any,
    *,
    verify_model_files: bool = False,
    allow_augmentor_mismatch: bool = False,
    _checked_models: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Bind sealed length plans to the actual resolved runtime augmentor config.

    Do not instantiate processors or open plans to discover a mismatch. Local
    processor transport compatibility additionally verifies pinned non-weight
    files; explicit verify_model_files also checks them without a config change.
    allow_augmentor_mismatch permits config/order changes, including changed supervision;
    it retains descriptor integrity and pinned model-file checks. It does not establish
    equivalence of the new processor or augmentors.
    Callers must validate the sealed manifest first. Opaque fingerprints cannot
    establish runtime identity; rebuild their catalogs with the resolved config.
    """
    runtime_config = canonicalize_rollout_value(augmentor_config)
    if not isinstance(runtime_config, Mapping):
        raise ValueError("Runtime augmentor_config must be a mapping.")
    runtime_templates = chat_template_artifacts(runtime_config)
    checked_models: dict[str, dict[str, Any]] = {} if _checked_models is None else _checked_models
    for current_manifest in manifests:
        shared_contract = current_manifest.get("shared_contract")
        for entry in current_manifest["datasets"]:
            descriptor = entry.get("descriptor", entry.get("sample_catalog"))
            if not isinstance(descriptor, Mapping):
                raise ValueError("Packed dataset has no preprocessing descriptor.")
            expected_fingerprint = str(descriptor["preprocessing_fingerprint"])
            preprocessing = descriptor.get("preprocessing")
            if isinstance(preprocessing, Mapping):
                if runtime_templates != preprocessing.get("chat_template_artifacts", {}):
                    raise ValueError(
                        "Runtime chat template files differ from the measured catalog; rebuild catalogs and plans."
                    )
                if "legacy_preprocessing_fingerprint" in preprocessing or "legacy_preprocessing_evidence" in descriptor:
                    raise ValueError("Historical catalog recovery is unsupported; rebuild from source.")
                aligned = align_default_system_prompt_stage(augmentor_config, preprocessing.get("augmentor_config"))
                if (
                    not allow_augmentor_mismatch
                    and "augmentor_order" in preprocessing
                    and preprocessing["augmentor_order"] != list(aligned)
                ):
                    raise ValueError("Runtime augmentor order differs from the measured catalog.")
                model_files = preprocessing.get("model_preprocessing_artifacts")
                if not isinstance(preprocessing.get("augmentor_config"), Mapping):
                    raise ValueError(
                        "Packed catalog has no resolved augmentor_config; rebuild the catalog from the pinned source "
                        "with the training augmentor configuration. Opaque fingerprints are not runtime proof."
                    )
                actual_preprocessing = {
                    **preprocessing,
                    "augmentor_config": _runtime_augmentors(
                        preprocessing["augmentor_config"]
                        if allow_augmentor_mismatch
                        else canonicalize_rollout_value(aligned),
                        preprocessing["augmentor_config"],
                        model_files,
                        verify_model_files=verify_model_files,
                        checked_models=checked_models,
                    ),
                }
                # Reuse the catalog's canonical fingerprint construction without any
                # filesystem access; the generated validation-only URI is never read.
                actual_fingerprint = build_sample_catalog_descriptor(
                    descriptor["dataset"],
                    preprocessing_contract=actual_preprocessing,
                    catalog_root_uri="/runtime-preprocessing-validation",
                )["preprocessing_fingerprint"]
            else:
                if not isinstance(shared_contract, Mapping):
                    raise ValueError(
                        "Packed recipe has no shared preprocessing contract; rebuild the catalog from the pinned source and "
                        "training configuration. Opaque fingerprints are not runtime proof."
                    )
                expected_contract = canonicalize_rollout_value(shared_contract)
                if (
                    canonical_json_sha256(expected_contract) != descriptor.get("shared_contract_sha256")
                    or rollout_fingerprint(expected_contract) != expected_fingerprint
                ):
                    raise ValueError("Packed descriptor does not match its shared preprocessing contract.")
                expected_preprocessing = expected_contract.get("preprocessing")
                if not isinstance(expected_preprocessing, Mapping) or not isinstance(
                    expected_preprocessing.get("augmentor_config"), Mapping
                ):
                    raise ValueError("Rebuild the catalog with the resolved training augmentor_config.")
                if runtime_templates != expected_preprocessing.get("chat_template_artifacts", {}):
                    raise ValueError(
                        "Runtime chat template files differ from the measured catalog; rebuild catalogs and plans."
                    )
                aligned = align_default_system_prompt_stage(
                    augmentor_config, expected_preprocessing["augmentor_config"]
                )
                if (
                    not allow_augmentor_mismatch
                    and aligned is not augmentor_config
                    and "augmentor_order" in expected_preprocessing
                    and expected_preprocessing["augmentor_order"] != list(aligned)
                ):
                    raise ValueError("Runtime augmentor order differs from the measured catalog.")
                runtime_contract = {
                    **expected_contract,
                    "preprocessing": {
                        **expected_preprocessing,
                        "augmentor_config": _runtime_augmentors(
                            expected_preprocessing["augmentor_config"]
                            if allow_augmentor_mismatch
                            else canonicalize_rollout_value(aligned),
                            expected_preprocessing["augmentor_config"],
                            expected_contract.get("model_preprocessing_artifacts"),
                            verify_model_files=verify_model_files,
                            checked_models=checked_models,
                        ),
                    },
                }
                actual_fingerprint = rollout_fingerprint(runtime_contract)
            if actual_fingerprint != expected_fingerprint:
                name = descriptor["dataset"]["name"]
                raise ValueError(
                    f"Runtime preprocessing fingerprint mismatch for dataset {name!r}: "
                    f"expected {expected_fingerprint}, got {actual_fingerprint}. "
                    "Use the preprocessing config that built the catalog or rebuild the catalog and plans."
                )


def _preprocessing_worker() -> None:
    """Metadata subprocesses never need a training GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def pack_metadata_workers(segments: int) -> int:
    """Bound temporary metadata parallelism by the CPUs available to each rank."""
    local_ranks = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    return min(4, max(1, segments // 2), max(1, len(os.sched_getaffinity(0)) // local_ranks))


class ValidatedPackPreprocessing:
    """One loader initialization validates all manifests and reads each model once.

    The result belongs only to these immutable manifests and this runtime config;
    it is not a process-global file/hash cache or a verification skip switch.
    """

    def __init__(
        self,
        manifests: list[dict[str, Any]],
        augmentor_config: Any,
        *,
        allow_augmentor_mismatch: bool,
        verify_model_files: bool,
        _checked_models: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        workers = pack_metadata_workers(len(manifests))
        checked_models: dict[str, dict[str, Any]] = {} if _checked_models is None else dict(_checked_models)
        if workers > 1:
            # Establish shared model-file evidence in the parent, once per
            # preprocessing profile, before sending only its hashes to children.
            # Children still check every descriptor against the actual runtime.
            profiles: set[str] = set()
            for manifest in manifests:
                for entry in manifest["datasets"]:
                    descriptor = entry.get("descriptor", entry.get("sample_catalog"))
                    if not isinstance(descriptor, Mapping):
                        raise ValueError("Packed dataset has no preprocessing descriptor.")
                    profile = str(descriptor["preprocessing_fingerprint"])
                    if profile not in profiles:
                        _validate_runtime_pack_preprocessing(
                            ({**manifest, "datasets": [entry]},),
                            augmentor_config,
                            verify_model_files=verify_model_files,
                            allow_augmentor_mismatch=allow_augmentor_mismatch,
                            _checked_models=checked_models,
                        )
                        profiles.add(profile)
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_preprocessing_worker,
            ) as executor:
                checks = [
                    executor.submit(
                        _validate_runtime_pack_preprocessing,
                        manifests[worker::workers],
                        augmentor_config,
                        verify_model_files=verify_model_files,
                        allow_augmentor_mismatch=allow_augmentor_mismatch,
                        _checked_models=checked_models,
                    )
                    for worker in range(workers)
                ]
                for check in checks:
                    check.result()
        else:
            _validate_runtime_pack_preprocessing(
                manifests,
                augmentor_config,
                verify_model_files=verify_model_files,
                allow_augmentor_mismatch=allow_augmentor_mismatch,
                _checked_models=checked_models,
            )
        self._manifest_ids: frozenset[str] = frozenset(manifest["manifest_sha256"] for manifest in manifests)
        self._augmentor_config: Any = canonicalize_rollout_value(augmentor_config)
        self._allow_augmentor_mismatch: bool = allow_augmentor_mismatch

    def validate(self, manifest: Mapping[str, Any], augmentor_config: Any, allow_augmentor_mismatch: bool) -> None:
        if (
            manifest["manifest_sha256"] not in self._manifest_ids
            or canonicalize_rollout_value(augmentor_config) != self._augmentor_config
            or allow_augmentor_mismatch != self._allow_augmentor_mismatch
        ):
            raise ValueError("Pack manifest or runtime config changed after preprocessing validation")


def _unwrap_augmentor(augmentor: Any) -> Any:
    """Unwrap only the reviewed RNG wrapper; unknown wrappers remain inadmissible."""
    current = augmentor
    seen: set[int] = set()
    while type(current) is DeterministicAugmentor:
        if id(current) in seen:
            raise ValueError("Cyclic DeterministicAugmentor wrapper in offline-pack preprocessing.")
        seen.add(id(current))
        current = current.augmentor
    return current


def validate_seed_free_pack_preprocessing(
    augmentors: Iterable[Any],
    *,
    augmentor_url_root: str,
) -> None:
    """Require one immutable augmented view for each measured source row.

    The v3 offline-pack contract represents one Lance row as one immutable
    conversation sample. Conversation choice and text/media reordering must
    therefore be single-view or explicitly pinned to one sample epoch; random
    video view selection remains unsupported. Known dataset formatters
    may use identity-seeded randomness only with an explicitly fixed epoch,
    so catalog construction, repeated packing epochs and recovery see the
    same view. Ordinary epoch-varying deterministic wrappers are insufficient.

    This validates the packed path; it does not rewrite the ordinary loader.
    BytesToMedia already defaults to random_augmentation=False in the shared
    Reasoner path. Packing-specific changes are a pinned conversation choice and
    text/media order, and raising on resource-dependent video decode
    timeouts instead of recording them as fixed data drops. The ordinary loader
    keeps its existing video augmentation and timeout defaults.
    Reproducible membership/lengths do not promise bitwise GPU gradients; the
    latter require the model's separate numerical-determinism setting.
    """
    # Empty roots use the native media_root_plus_dataset_name policy. Their
    # per-row roots are not known here, so validate every URL formatter as active.

    prompt_format_found = False
    shuffle_found = False
    for wrapped in augmentors:
        augmentor = _unwrap_augmentor(wrapped)
        class_name = f"{type(augmentor).__module__}.{type(augmentor).__qualname__}"
        policy = _SEED_FREE_PACK_AUGMENTOR_POLICIES.get(class_name)
        if policy is None:
            raise ValueError(
                f"Unregistered offline-pack augmentor: {class_name}. "
                "Audit its seed-free behavior and register an explicit validation policy before measuring catalogs or training."
            )
        if policy == "prompt":
            prompt_format_found = True
            fixed_conversation_view = (
                type(wrapped) is DeterministicAugmentor
                and wrapped.augmentor is augmentor
                and wrapped.fixed_sample_epoch is not None
            )
            if not bool(getattr(augmentor, "require_single_conversation", False)) and not fixed_conversation_view:
                raise ValueError(
                    "Offline packing requires a single conversation or a direct DeterministicAugmentor "
                    "with fixed_sample_epoch to pin the conversation choice."
                )
            if float(getattr(augmentor, "strip_thinking_prob", 0.0)) not in (0.0, 1.0):
                raise ValueError("Seed-free offline packing requires strip_thinking_prob to be 0.0 or 1.0.")
            if getattr(augmentor, "text_chat_order", "text_end") not in ("text_start", "text_end"):
                raise ValueError("Seed-free offline packing requires a fixed PromptFormat text_chat_order.")
        elif policy == "shuffle":
            shuffle_found = True
            fixed_order = (
                type(wrapped) is DeterministicAugmentor
                and wrapped.augmentor is augmentor
                and wrapped.fixed_sample_epoch is not None
            )
            if float(getattr(augmentor, "shuffle_ratio", -1.0)) != 0.0 and not fixed_order:
                raise ValueError(
                    "Seed-free offline packing requires ShuffleTextMediaOrder(shuffle_ratio=0.0) or a direct "
                    "DeterministicAugmentor with fixed_sample_epoch to pin the text/media order."
                )
        elif policy == "system_prompt":
            fixed_view = (
                type(wrapped) is DeterministicAugmentor
                and wrapped.augmentor is augmentor
                and wrapped.fixed_sample_epoch is not None
            )
            probability = getattr(augmentor, "prob")
            random_choice = probability not in (0.0, 1.0) or getattr(augmentor, "replacement_prompt", None) is None
            if probability is not None and probability > 0.0 and random_choice and not fixed_view:
                raise ValueError(
                    "Offline packing requires a deterministic SystemPromptInjection or a direct "
                    "DeterministicAugmentor with fixed_sample_epoch to pin prompt insertion."
                )
        elif policy == "video":
            decoder_params = dict(getattr(augmentor, "video_decoder_params", {}))
            if not decoder_params.get("raise_on_decode_timeout", False):
                raise ValueError(
                    "Offline packing requires BytesToMedia(raise_on_decode_timeout=True); "
                    "resource-dependent decode timeouts must not change catalog membership."
                )
            if bool(decoder_params.get("random_augmentation", False)):
                raise ValueError("Seed-free offline packing requires video random_augmentation=False.")
            if decoder_params.get("frame_count_random_range") is not None:
                raise ValueError("Seed-free offline packing requires frame_count_random_range=None.")

        elif policy == "inactive_url":
            url_patterns = getattr(augmentor, "urls_needs_timestamp", None)
            if url_patterns and (
                not augmentor_url_root or any(str(pattern) in augmentor_url_root for pattern in url_patterns)
            ):
                if hasattr(augmentor, "stable_candidate_order") and not augmentor.stable_candidate_order:
                    raise ValueError(
                        "Offline packing requires stable_candidate_order=True for active category/subject "
                        "formatters; fixed RNG seeds cannot stabilize Python set iteration. Rebuild the catalog."
                    )
                # A nested wrapper can reseed from the unmodified sample epoch;
                # admit active formatters only with a direct fixed-view wrapper.
                fixed_view = (
                    type(wrapped) is DeterministicAugmentor
                    and wrapped.augmentor is augmentor
                    and wrapped.fixed_sample_epoch is not None
                )
                if not fixed_view:
                    raise ValueError(
                        "Offline packing requires an explicitly fixed sample epoch on a direct DeterministicAugmentor "
                        "for an active stochastic dataset formatter: "
                        f"{class_name} matches {augmentor_url_root!r}."
                    )
        elif policy != "deterministic":
            raise ValueError(f"Unknown offline-pack augmentor validation policy: {policy!r}.")

    if not prompt_format_found:
        raise ValueError("Seed-free offline packing requires a PromptFormat augmentor.")
    if not shuffle_found:
        raise ValueError("Seed-free offline packing requires a disabled or pinned ShuffleTextMediaOrder augmentor.")
