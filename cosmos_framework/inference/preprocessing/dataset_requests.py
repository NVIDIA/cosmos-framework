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

"""Dataset-driven inference: a training dataloader config as the request source (retirement row 9, map 4a).

Legacy ``packages/cosmos3/cosmos3/dataset.py`` ported onto the framework's config loaders and action datasets. The GCS/S3
staging half (``gcs_path_map`` / ``gcs_root_override`` / ``cache_dir`` / ``gcs_credentials``) lives in
:mod:`dataset_download` for the dataset-driven callers (benchmarks action evaluation, the Lance action viewer); the
request route itself reads local data only -- point ``root_override`` at staged data when no download is wanted.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, cast, get_args

import hydra
import pydantic
import tyro
from loguru import logger
from omegaconf import OmegaConf
from torch.utils.data import Dataset, IterableDataset
from typing_extensions import assert_never

from cosmos_framework.configs.core.legacy_identities import translate_document
from cosmos_framework.configs.core.serialization import deserialize_config_dict
from cosmos_framework.inference.preprocessing.dataset_download import (
    DEFAULT_GCS_CREDENTIALS,
    download_from_gcs_uri,
)
from cosmos_framework.inference.preprocessing.dataset_samples import (
    DatasetSamples,
    IterableDatasetSamples,
    MapDatasetSamples,
)
from cosmos_framework.inference.preprocessing.requests import (
    ConfigFileType,
    ResolvedFilePath,
    ResolvedPath,
    SetupArgs,
)
from cosmos_framework.inference.preprocessing.sample_selection import (
    DEFAULT_SAMPLE_SELECTION_SEED,
    DEFAULT_SAMPLE_SELECTION_STRATEGY,
    SampleSelectionStrategy,
    select_limited_indices,
)

Split = Literal["train", "val", "full"]
ModelMode = Literal["forward_dynamics", "inverse_dynamics", "wam"]
ALL_MODEL_MODES: list[str] = list(get_args(ModelMode))


def _apply_root_to_target(target: dict[str, Any], root: str | list[str]) -> None:
    """Set *root* on a single dataset config dict."""
    target["root"] = root
    logger.info(f"Overriding dataset root to {target['root']}")


def override_dataset_root(dataset_config: dict[str, Any], root: str | list[str]) -> None:
    """Inject a *root* override into the Hydra dataset config dict (legacy ``scripts/dataset_utils.py``).

    The config is expected to be a ``wrap_dataset(list_of_datasets=<inner>)`` structure. We set ``root`` on the inner
    dataset config so the dataset class uses the provided local path instead of its default. When *root* is a list it is
    used directly (one root per repo_id); a single string is broadcast to every entry. ``list_of_datasets`` may be a dict
    (single / narrowed entry) or a list of dataset-entry dicts.
    """
    inner = dataset_config.get("list_of_datasets", dataset_config)
    if isinstance(inner, list):
        for entry in inner:
            if isinstance(entry, dict):
                target = entry.get("dataset", entry)
                if isinstance(target, dict):
                    _apply_root_to_target(target, root)
    elif isinstance(inner, dict):
        _apply_root_to_target(inner, root)
    else:
        _apply_root_to_target(dataset_config, root)


def _select_dataloader(
    dataloaders_dict: Mapping[str, Any],
    dataset_name: str,
) -> tuple[str, dict[str, Any], dict[str, Any], Any]:
    """Pick the right dataloader entry from a multi-dataloader config.

    Selection strategy:
    1. If *dataset_name* exactly matches a leaf key in *dataloaders_dict*, use it.
    2. Otherwise, descend through nested ``dataloaders`` and require a unique
       leaf key or ``list_of_datasets`` entry whose ``name`` matches *dataset_name*.
    3. With no selector, fall back to the first dataset leaf in iteration order.

    Returns ``(dataset_key, dataloader_config, dataset_config, inner_ds)``
    where *dataset_config* is a mutable plain dict (via
    ``OmegaConf.to_container``) and *inner_ds* is the (possibly narrowed)
    ``list_of_datasets`` value. Nested keys include their parent path so ambiguous
    selections identify the conflicting loaders.
    """

    def _leaves(loaders: Mapping[str, Any], prefix: str = "") -> list[tuple[str, dict[str, Any]]]:
        leaves: list[tuple[str, dict[str, Any]]] = []
        for key, entry in loaders.items():
            path = f"{prefix}/{key}" if prefix else key
            dl_cfg = entry["dataloader"]
            if "dataset" in dl_cfg:
                leaves.append((path, dl_cfg))
            elif "dataloaders" in dl_cfg:
                leaves.extend(_leaves(dl_cfg["dataloaders"], path))
        return leaves

    def _resolve(key: str, dl_cfg: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any], Any]:
        raw_ds = dl_cfg["dataset"]
        if not OmegaConf.is_config(raw_ds):
            raw_ds = OmegaConf.create(raw_ds)
        ds_cfg = cast(dict[str, Any], OmegaConf.to_container(raw_ds, resolve=True))
        return key, dl_cfg, ds_cfg, ds_cfg.get("list_of_datasets")

    leaves = _leaves(dataloaders_dict)
    if not leaves:
        raise ValueError("No dataloader with a dataset was found")

    if dataset_name:
        exact_keys = [(key, cfg) for key, cfg in leaves if key == dataset_name]
        key_matches = exact_keys or [(key, cfg) for key, cfg in leaves if key.rsplit("/", 1)[-1] == dataset_name]
        if len(key_matches) == 1:
            return _resolve(*key_matches[0])
        if key_matches:
            raise ValueError(
                f"dataset={dataset_name!r} matches multiple dataloaders: {[key for key, _ in key_matches]}"
            )

        matches: list[tuple[str, dict[str, Any], int]] = []
        available: dict[str, list[str | None]] = {}
        for candidate_key, candidate_cfg in leaves:
            # Resolve only the selected dataset. Other streams may depend on model
            # or tokenizer bindings that are irrelevant to this evaluation family.
            inner = candidate_cfg["dataset"].get("list_of_datasets")
            available[candidate_key] = []
            if isinstance(inner, Sequence):
                available[candidate_key] = [e.get("name") for e in inner if isinstance(e, Mapping)]
                for index, entry in enumerate(inner):
                    if isinstance(entry, Mapping) and entry.get("name") == dataset_name:
                        matches.append((candidate_key, candidate_cfg, index))
        if len(matches) == 1:
            key, dl_cfg, index = matches[0]
            _, _, ds_cfg, inner = _resolve(key, dl_cfg)
            inner = [inner[index]]
            ds_cfg["list_of_datasets"] = inner
            logger.info(f"Narrowed list_of_datasets to single entry: {dataset_name!r}")
            return key, dl_cfg, ds_cfg, inner
        if matches:
            raise ValueError(
                f"dataset={dataset_name!r} matches multiple dataset entries: {[match[0] for match in matches]}"
            )
        raise ValueError(
            f"dataset={dataset_name!r} not found in any dataloader. "
            f"Available dataloaders and their datasets: {available}"
        )

    return _resolve(*leaves[0])


def _apply_dataset_kwargs(target: dict[str, Any], overrides: dict[str, Any], *, prefix: str = "") -> None:
    """Apply dataset kwargs to a Hydra dataset config, merging nested dicts."""
    for key, value in overrides.items():
        display_key = f"{prefix}.{key}" if prefix else key
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _apply_dataset_kwargs(current, value, prefix=display_key)
            continue
        logger.info(f"Overriding dataset {display_key}={current!r} -> {value!r}")
        target[key] = value


class DatasetArgs(pydantic.BaseModel):
    """Arguments controlling which dataset to load and how to prepare it.

    The Hydra ``config_file`` and ``experiment`` used to resolve the dataset
    are supplied separately (typically from the setup args) so that CLI
    flag names never collide with the model's setup arguments.
    """

    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    dataset_experiment: str = ""
    """Hydra experiment for the dataset config. If empty, the setup experiment is used."""

    dataset: str = ""
    """Dataset selector (matched against dataloader keys or list_of_datasets names)."""
    sample_name: str = ""
    """Override the dataset name used in sample paths (output directories, ground truth).
    Falls back to ``dataset`` if empty."""
    dataset_split: Split = "val"
    """Dataset split."""
    model_mode: ModelMode | Literal["joint", "vision", "policy", "policy_id_wam"] = "joint"
    """Model mode(s) to iterate / dispatch on. ``joint`` expands to all three action modes
    (forward_dynamics / inverse_dynamics / wam). ``vision`` dispatches the eval script to
    score pre-generated videos against a GT directory (no inference). ``policy_id_wam``
    expands to Policy / ID / WAM in that order; ``policy`` predicts actions from each camera's first frame."""

    policy_num_steps: pydantic.PositiveInt = 10
    """Policy sampling steps, independent of the common ID/WAM sampling override."""
    mode_sample_limits: dict[str, pydantic.NonNegativeInt] = {}
    """Optional per-mode caps applied to the shared selected source windows before distributed sharding.
    For the historical 250-request Policy/ID/WAM profile use 84, 84, 82 with num_samples=84.
    """
    num_samples: int | None = pydantic.Field(default=None, gt=0)
    """Maximum distinct source windows shared by all modes, before mode caps."""
    sample_selection_strategy: SampleSelectionStrategy = DEFAULT_SAMPLE_SELECTION_STRATEGY
    """How to select ``num_samples`` from the candidate sample ids."""
    sample_selection_seed: int = DEFAULT_SAMPLE_SELECTION_SEED
    """Seed used when ``sample_selection_strategy`` is ``deterministic_random``."""
    sample_stride: int = 1
    """Stride between sample indices."""
    gcs_path_map: dict[str, str] = {}
    """Mapping from the config's dataset root paths to the GCS S3-compatible URIs to stage them from (legacy
    ``dataset.py:160``)."""
    gcs_credentials: str = DEFAULT_GCS_CREDENTIALS
    """GCS S3-compatible credentials file; ``COSMOS_GCP_CHECKPOINT_CREDS`` (base64 JSON) takes precedence."""
    root_override: str = ""
    """Override the dataset root path without downloading. Takes precedence over ``gcs_path_map``."""
    gcs_root_override: str = ""
    """S3 URI to download and use as the dataset root. Takes precedence over ``gcs_path_map``."""
    force_download: bool = False
    """Re-download even when the cache's completion sentinel exists."""
    dataset_name_override: str = ""
    """Override the inner dataset's name field after narrowing."""
    dataset_kwargs: dict[str, Any] = {}
    """Extra keyword arguments applied to the inner dataset config before instantiation.
    Useful for overriding constructor parameters like ``snap_to_subtask`` or ``max_subtasks_per_episode``."""
    transform_kwargs: dict[str, Any] = {}
    """Extra keyword arguments applied to the outer action transform before instantiation."""
    cache_dir: Annotated[ResolvedPath | None, tyro.conf.arg(aliases=("-c",))] = None
    """Local cache directory for GCS downloads. Required when ``gcs_path_map`` or ``gcs_root_override`` triggers one."""

    config_file: ResolvedFilePath | None = None
    """Path to a serialized YAML dataset config file."""

    @property
    def dataset_label(self) -> str:
        """Label used for sample output paths; falls back to the selector when unset."""
        return self.sample_name or self.dataset


def resolve_dataset_transforms(dataset: Any) -> tuple[Any, Any]:
    """Split a dataset's transform into ``(outer, self_applied)``.

    ``ActionUnifiedIterableDataset`` owns schema conversion outside its plain
    transform pipeline, so indexed evaluation must retain its bound sample transform.

    ``LanceActionSamplerDataset`` already applies the Action transform inside
    ``__getitem__``, so it must not have it applied a second time.
    ``ActionTransformPipeline`` is not idempotent: it normalizes and pads the action and
    overwrites ``action_raw``, so a second pass corrupts the sample. It also exposes no
    ``get_action_normalizer``, so leaving the transform set makes ``MapDatasetSamples``
    raise instead.

    The self-applied transform is returned rather than dropped so the text-tokenizer
    guard can still reach it.
    """
    # Keep Action-specific imports lazy so generic dataset callers do not load
    # the Action dataset stack.
    from cosmos_framework.datasets.generator.action.unified_dataset import ActionUnifiedIterableDataset

    if isinstance(dataset, ActionUnifiedIterableDataset):
        return dataset.transform_sample, None
    return getattr(dataset, "transform", None), None


def disable_text_tokenizers(*transforms: Any) -> None:
    """Turn off text tokenization on every transform that has it.

    Bound sample transforms are followed back to their owner's transform pipeline.
    The tokenizer produces ``text_token_ids`` for training only; during inference the
    model re-tokenizes from the caption string (see
    ``OmniMoTModel._get_inference_text_tokens``). Leaving it on emits variable-length
    ``text_token_ids`` that fail to batch, and breaks in environments where
    ``apply_chat_template`` returns a dict.
    """
    for transform in transforms:
        owner = getattr(transform, "__self__", None)
        tokenizer_transform = getattr(owner, "transform", None) or transform
        if tokenizer_transform is not None and hasattr(tokenizer_transform, "text_tokenizer"):
            tokenizer_transform.text_tokenizer = None


def _fixed_resolution(declared: Any) -> str | None:
    """Return a declared resolution only when it names a single tier.

    A sequence is a multi-resolution POLICY, not a tier: the Lance action sampler
    resolves one tier per sample from it (``lance_action_sampler._resolve_resolution``),
    so the clips in one dataset legitimately differ. Forcing the policy on every sample
    is both wrong and unrepresentable -- ``OmniSampleOverrides.resolution`` is a
    single-value ``Literal`` and rejects the sequence outright.

    Returning ``None`` here hands the decision to ``DatasetSamples``, which already
    derives each sample's resolution from its own video shape.
    """
    if declared is None or isinstance(declared, str):
        return declared
    if isinstance(declared, Sequence):
        logger.info(f"Dataset declares a multi-resolution policy {tuple(declared)!r}; deriving it per sample.")
        return None
    return declared


def _identity_rewrites(before: Any, after: Any) -> list[tuple[str, str]]:
    """The (old, new) ``_target_`` / ``_type`` pairs ``translate_document`` rewrote, for the log."""
    pairs: list[tuple[str, str]] = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key, old in before.items():
            new = after.get(key)
            if key in ("_target_", "_type") and isinstance(old, str) and old != new:
                pairs.append((old, str(new)))
            else:
                pairs.extend(_identity_rewrites(old, new))
    elif isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        for old, new in zip(before, after, strict=False):
            pairs.extend(_identity_rewrites(old, new))
    return pairs


def create_dataset(
    args: DatasetArgs,
    config_args: SetupArgs | None = None,
) -> DatasetSamples:
    """Load a dataset and return a lazy ``DatasetSamples`` iterator of ``(sample_args, data_batch)`` pairs.

    Two config sources are supported (mirroring checkpoint handling):

    * **config store:** provide ``config_args`` with
      ``config_file`` + ``experiment`` to resolve the config via Hydra.
    * **YAML:** set ``args.dataset_yaml`` to a serialized YAML config

    Args:
        args: Dataset selection and download parameters.
        config_args: Hydra config arguments (internal config store).
    """

    # --- load config ----------------------------------------------------------
    if args.config_file is not None:
        config = deserialize_config_dict(args.config_file)
    elif config_args is not None:
        if args.dataset_experiment:
            config_args = config_args.model_copy(update={"experiment": args.dataset_experiment})
        # The composed TRAINING config carries the dataloaders (the inference view only exposes the model); YAML/JSON
        # configs use the dict path, as the original did.
        if config_args.config_file_type == ConfigFileType.MODULE:
            config = config_args.load_training_config()
        else:
            config = deserialize_config_dict(Path(config_args.config_file))
    else:
        raise ValueError("Provide 'config_args' or set 'dataset_yaml'")

    def _cfg(key: str) -> Any:
        return config[key] if isinstance(config, dict) else getattr(config, key)

    _train = _cfg("dataloader_train")
    _val = _cfg("dataloader_val")

    if args.dataset_split == "train":
        dataloaders_config = _train
    elif args.dataset_split in ("val", "full"):
        dataloaders_config = _val if _val is not None else _train
    else:
        assert_never(args.dataset_split)
    assert dataloaders_config is not None, "Neither dataloader_val nor dataloader_train found in config"

    dataloaders_dict: dict[str, Any] = dataloaders_config["dataloaders"]
    dataset_key, _, dataset_config, inner_ds = _select_dataloader(dataloaders_dict, args.dataset)
    logger.info(f"Selected dataloader {dataset_key!r} for dataset={args.dataset!r}")

    if isinstance(inner_ds, list):
        if len(inner_ds) == 1 and isinstance(inner_ds[0], dict):
            inner_ds = inner_ds[0]
        else:
            raise ValueError("Use --dataset to select a single dataset entry by name.")

    # --- resolve the inner dataset target -------------------------------------
    # Dataset config fields may be nested inside inner_ds["dataset"] when the
    # full dataset_entry wrapper dict is preserved (after _select_dataloader narrowing),
    # or live directly on inner_ds when the raw dataset dict is returned.
    _inner = inner_ds
    if isinstance(inner_ds, dict) and isinstance(inner_ds.get("dataset"), dict):
        _inner = inner_ds["dataset"]

    # --- apply dataset_name override ------------------------------------------
    if args.dataset_name_override and isinstance(_inner, dict):
        for key in ("dataset_name", "name"):
            if key in _inner:
                logger.info(f"Overriding inner dataset {key}={_inner[key]!r} -> {args.dataset_name_override!r}")
                _inner[key] = args.dataset_name_override
                break

    # --- resolve root via overrides / gcs_path_map and download (legacy: dataset.py:328-384) ----------
    root_override: str | list[str] = ""
    config_root = _inner.get("root") if isinstance(_inner, dict) else None
    if args.root_override:
        root_override = args.root_override
    elif args.gcs_root_override:
        if args.cache_dir is None:
            raise ValueError("cache_dir is required when gcs_root_override triggers a download")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        root_override = str(
            download_from_gcs_uri(
                args.gcs_root_override,
                args.cache_dir,
                gcs_credentials=args.gcs_credentials,
                force_download=args.force_download,
            )
        )
        logger.info(f"Downloaded dataset from {args.gcs_root_override} to {root_override}")
    elif (config_root is not None) and args.gcs_path_map:
        root_is_sequence = False
        if isinstance(config_root, str):
            orig_roots: list[str] = [config_root]
        elif isinstance(config_root, (list, tuple)):
            root_is_sequence = True
            orig_roots = list(config_root)
        else:
            raise ValueError(f"Unexpected root type: {type(config_root)}")
        if args.cache_dir is None:
            raise ValueError("cache_dir is required when gcs_path_map triggers a download")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        for i, orig_root in enumerate(orig_roots):
            if orig_root.startswith("s3://"):
                # Already an S3 URI -- use directly, no mapping needed.
                logger.info(f"Root {orig_root} is already an S3 URI, skipping gcs_path_map")
                continue
            uri = args.gcs_path_map.get(orig_root.rstrip("/"))
            if uri is None:
                raise ValueError(f"No entry found in gcs_path_map for root='{orig_root.rstrip('/')}'")
            orig_roots[i] = str(
                download_from_gcs_uri(
                    uri,
                    args.cache_dir,
                    gcs_credentials=args.gcs_credentials,
                    force_download=args.force_download,
                    dataset_name_override=args.dataset_name_override,
                )
            )
        if orig_roots:
            root_override = orig_roots if root_is_sequence else orig_roots[0]
    if root_override:
        override_dataset_root(dataset_config, root_override)

    # --- override split -------------------------------------------------------
    if isinstance(_inner, dict) and "split" in _inner:
        _inner["split"] = args.dataset_split
        logger.info(f"Overriding dataset split to {args.dataset_split!r}")

    if isinstance(_inner, dict) and "is_val" in _inner:
        is_val = args.dataset_split == "val"
        _inner["is_val"] = is_val
        logger.info(f"Overriding dataset is_val to {is_val!r}")

    # --- disable training-only augmentations for val and 'full' --------------------------
    if args.dataset_split in ("val", "full") and "cfg_dropout_rate" in dataset_config:
        dataset_config["cfg_dropout_rate"] = 0.0
        logger.info("Overriding cfg_dropout_rate to 0.0 for val export")

    # --- disable shuffle for val dataset export -------------------------------
    if args.dataset_split == "val" and isinstance(_inner, dict) and "shuffle" in _inner:
        _inner["shuffle"] = False
        logger.info("Overriding dataset shuffle to False for val export")

    # --- apply transform_kwargs overrides -------------------------------------
    if args.transform_kwargs:
        _apply_dataset_kwargs(dataset_config, args.transform_kwargs)

    # --- apply dataset_kwargs overrides (resolution handled separately) ------
    # resolution is only written to _inner when the Hydra config already declares it,
    # so constructors that don't accept it (e.g. HandPoseDataset) are left untouched.
    resolution_override: str | None = args.dataset_kwargs.get("resolution")
    other_kwargs = {k: v for k, v in args.dataset_kwargs.items() if k != "resolution"}
    if other_kwargs and isinstance(_inner, dict):
        _apply_dataset_kwargs(_inner, other_kwargs)
    if resolution_override is not None and isinstance(_inner, dict) and "resolution" in _inner:
        _inner["resolution"] = resolution_override

    # resolution for the outer transform: kwargs → inner Hydra config → outer Hydra config
    resolution: str | None = resolution_override
    if resolution is None and isinstance(inner_ds, dict):
        resolution = _fixed_resolution(inner_ds.get("resolution"))
    if resolution is None:
        resolution = _fixed_resolution(dataset_config.get("resolution"))

    # --- instantiate dataset --------------------------------------------------
    # Training configurations name datasets / transforms / processors under the frozen Cosmos3 root; the route
    # instantiates the framework's twins so the dataset, codec and mapping classes agree within one implementation
    # (a frozen identity without a framework owner raises -- the frozen tree is never a provider here).
    framework_config = translate_document(dataset_config)
    for old, new in _identity_rewrites(dataset_config, framework_config):
        logger.info(f"Dataset identity {old} -> {new}")
    dataset_config = framework_config
    logger.info(f"Instantiating dataset with config: {dataset_config}")
    dataset: Dataset = hydra.utils.instantiate(dataset_config)
    dataset_size = len(dataset)  # type: ignore

    transform, self_applied_transform = resolve_dataset_transforms(dataset)
    if self_applied_transform is not None:
        logger.info(f"{type(dataset).__name__} applies its own transform; skipping the outer transform.")
    if isinstance(dataset, IterableDataset):
        inner = getattr(dataset, "dataset", None)
        raw = getattr(inner, "dataset", inner)
        if raw is not None and hasattr(raw, "__getitem__"):
            dataset = raw

    if hasattr(dataset, "_register_sources") and hasattr(dataset, "_all_shard_roots") and dataset_size == 0:
        dataset._register_sources()
        dataset_size = len(dataset)  # type: ignore

    def _create_dataset_samples(ds: Dataset, m: list[str], ids: list[int]) -> DatasetSamples:
        sample_overrides_data = config_args.sample_overrides.model_dump(exclude_none=True) if config_args else {}
        # None when the dataloader config declares no schema: the bound sample transform's owner decides (today's
        # ActionUnifiedIterableDataset carries the schema itself; the original forced "native" here).
        declared_schema = dataset_config.get("action_schema")
        action_schema = None if declared_schema is None else str(declared_schema)
        if isinstance(ds, IterableDataset):
            return IterableDatasetSamples(
                ds,
                m,
                ids,
                transform,
                resolution,
                args.dataset_label,
                sample_overrides_data,
                action_schema,
                args.mode_sample_limits,
                args.policy_num_steps,
            )
        return MapDatasetSamples(
            ds,
            m,
            ids,
            transform,
            resolution,
            args.dataset_label,
            sample_overrides_data,
            action_schema,
            args.mode_sample_limits,
            args.policy_num_steps,
        )

    # --- compute sample indices -----------------------------------------------
    sample_ids = list(range(0, dataset_size, args.sample_stride))
    sample_ids = select_limited_indices(
        sample_ids,
        limit=args.num_samples,
        strategy=args.sample_selection_strategy,
        seed=args.sample_selection_seed,
        namespace=args.sample_name or args.dataset,
    )

    if args.model_mode == "joint":
        modes = list(ALL_MODEL_MODES)
    elif args.model_mode == "policy_id_wam":
        modes = ["policy", "inverse_dynamics", "wam"]
    else:
        modes = [args.model_mode]

    disable_text_tokenizers(transform, self_applied_transform)

    samples = _create_dataset_samples(dataset, modes, sample_ids)
    logger.info(f"Created lazy iterator for {len(samples)} samples across modes {modes}")
    return samples
