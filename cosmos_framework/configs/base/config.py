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


"""Training configuration composition for the canonical Trainer."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import pkgutil
import sys
import threading
import time
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from typing import Any, Dict, List, Literal, Optional, Type, overload

import attr
import attrs
import torch
from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from loguru import logger as logging
from omegaconf import DictConfig, OmegaConf

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.configs.core.config import CheckpointConfig as CheckpointConfig
from cosmos_framework.configs.core.config import CompileConfig as CompileConfig
from cosmos_framework.configs.core.config import CpuMemoryProfilerConfig as CpuMemoryProfilerConfig
from cosmos_framework.configs.core.config import CuDNNConfig as CuDNNConfig
from cosmos_framework.configs.core.config import DDPConfig as DDPConfig
from cosmos_framework.configs.core.config import EMAConfig as EMAConfig
from cosmos_framework.configs.core.config import (
    GpuAllocatorProfilerConfig as GpuAllocatorProfilerConfig,
)
from cosmos_framework.configs.core.config import GpuMemoryProfilerConfig as GpuMemoryProfilerConfig
from cosmos_framework.configs.core.config import HFExportConfig as HFExportConfig
from cosmos_framework.configs.core.config import JITConfig as JITConfig
from cosmos_framework.configs.core.config import JobConfig as JobConfig
from cosmos_framework.configs.core.config import NsysProfilerConfig as NsysProfilerConfig
from cosmos_framework.configs.core.config import NVTXConfig as NVTXConfig
from cosmos_framework.configs.core.config import ObjectStoreConfig as ObjectStoreConfig
from cosmos_framework.configs.core.config import PowerEMAConfig as PowerEMAConfig
from cosmos_framework.configs.core.config import Profiling as Profiling
from cosmos_framework.configs.core.config import StragglerDetectionConfig as StragglerDetectionConfig
from cosmos_framework.configs.core.config import TorchProfilerConfig as TorchProfilerConfig
from cosmos_framework.configs.core.config import _is_attrs_instance as _is_attrs_instance
from cosmos_framework.configs.core.config import (
    _pretty_print_attrs_instance as _pretty_print_attrs_instance,
)
from cosmos_framework.configs.core.config import make_freezable as make_freezable
from cosmos_framework.configs.core.config import pretty_print_overrides as pretty_print_overrides
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.trainer import Trainer

try:
    from megatron.core import ModelParallelConfig

    USE_MEGATRON = True
except ImportError:
    # attrs/cattrs resolve postponed annotations even when this optional
    # backend is unavailable; its only valid configuration then is None.
    from types import NoneType as ModelParallelConfig

    USE_MEGATRON = False

_HYDRA_LOCK = threading.RLock()


@make_freezable
@attrs.define(slots=False)
class TrainerConfig:
    if TRAINING:
        # isort: off
        from cosmos_framework.trainer.trainer import Trainer

        # Import only the defaults, not the catalog that registers model-specific callbacks.
        from cosmos_framework.callbacks.ema import EMAModelCallback
        from cosmos_framework.callbacks.progress_bar import ProgressBarCallback
        from cosmos_framework.callbacks.wandb import WandBCallback
        # isort: on

        type: Type[Trainer] = Trainer
        # Set the callback class.
        # Defaults to the callbacks below.
        callbacks: LazyDict | None = LazyDict(
            dict(
                ema=L(EMAModelCallback)(),
                progress_bar=L(ProgressBarCallback)(),
                wandb=L(WandBCallback)(),
            )
        )

    # Opt in when a strict checkpoint needs moments for parameters without gradients.
    eager_init_optimizer_state: bool = False

    # distributed parallelism strategy
    distributed_parallelism: str = "ddp"
    # For large tensors in the input training data, when broadcasting to CP peer ranks, it is better
    # to broadcast them directly to avoid the memory explosion with pickling, which happens when
    # calling torch.distributed.broadcast_object_list.
    # Setting a threshold value lower than `sys.maxsize` will enable this optimization.
    cp_input_direct_broadcast_min_bytes: int = sys.maxsize
    # Distributed data parallel configs.
    ddp: DDPConfig = attrs.field(factory=DDPConfig)
    # cuDNN configs.
    cudnn: CuDNNConfig = attrs.field(factory=CuDNNConfig)
    # Set the random seed.
    seed: int = 0
    # Gradient scaler arguments (for torch.amp.GradScaler).
    grad_scaler_args: dict = attrs.field(factory=lambda: dict(enabled=False))
    # Maximum number of iterations to train the model.
    max_iter: int = 999999999
    # Native epoch schedule. When both values are positive, the trainer runs
    # num_epochs * steps_per_epoch optimizer updates and reports epoch progress.
    num_epochs: int | None = None
    steps_per_epoch: int | None = None
    # Maximum number of iterations to validate the model. If None, validate on the entire dataset.
    max_val_iter: int | None = None
    # How often we log the training stats.
    logging_iter: int = 100
    # Whether we want to run the validation routines.
    run_validation: bool = True
    # How often we evaluate on the validation set.
    validation_iter: int = 999999999
    # Validate every N completed epochs. A positive value takes priority over
    # validation_iter when steps_per_epoch is configured.
    validation_freq_in_epoch: int = 0
    # Keep a bounded validation iterator alive so its worker can prefetch between validation calls.
    prefetch_validation: bool = False
    # Whether to run the validation on the start of the training.
    run_validation_on_start: bool = False
    # Kill the process after N seconds since the last iteration (usually means dead job).
    timeout_period: int = 999999999
    # Tensor memory organization format.
    memory_format: torch.memory_format = torch.preserve_format
    # Gradient accumulation (update step every N iteration).
    grad_accum_iter: int = 1
    # Debug dataloading without training forward/backward or optimizer/scheduler updates.
    skip_model_update: bool = False
    # Sampling-only re-sample at learning rate 0 (e.g. fixed-clip KPI draws from a loaded checkpoint): every iteration
    # still fetches its batch, advances the context-parallel data window (unlike skip_model_update, the executor's
    # window slot too, so the sampling callback picks the same CP rank's batch) and runs the dataloading and
    # training-step start/end hooks, so the sampling callback draws from the batch as before. The training forward,
    # backward and optimizer step and their hooks are skipped: no gradients, optimizer or scheduler updates, and
    # step-end hooks get an empty output and a zero loss. It is a read: the trainer also makes every EMA update and
    # every checkpoint save a no-op (whatever the recipe sets for checkpoint.save_on_train_end / save_iter or the
    # callbacks do; the wall-clock checkpoint callback is disabled), so an EMA draw reads the EMA as the checkpoint load
    # left it. The trainer refuses it unless every learning rate is 0 and a sampling callback draws during the run
    # (and the skipped step refuses batches that carry action or sound). The draws stay the same when they do not read
    # the global random state the training step would have consumed (fixed-clip draws are seeded from their manifest
    # entry); check a new recipe with a bitwise A/B of its dumps before relying on it.
    sample_only: bool = False
    # Refuse to start when a cycle-based LR schedule (lambdacosine / lambdalinear without
    # ``scheduler.hold_after_last_cycle``) ends before the run does. Off by default: the run starts with a warning and
    # stops with a clear error at the first step past the schedule's end.
    strict_lr_schedule_horizon: bool = False
    # Straggler Detection config
    straggler_detection: StragglerDetectionConfig = attrs.field(factory=StragglerDetectionConfig)
    # Profiling config
    profiling: Profiling = attrs.field(factory=Profiling)
    compile_config: CompileConfig = attrs.field(factory=CompileConfig)

    # Whether to save the checkpoint at iteration 0.
    save_zero_checkpoint: bool = False


@make_freezable
@attrs.define(slots=False)
class Config:
    """Config for an the internal repository job.

    See /README.md/Configuration System for more info.
    """

    # Model configs.
    model: LazyDict
    # Optimizer configs.
    optimizer: LazyDict
    # Scheduler configs.
    scheduler: LazyDict
    # Training data configs.
    dataloader_train: LazyDict | None
    # Validation data configs.
    dataloader_val: LazyDict | None

    # Training job configs.
    job: JobConfig = attrs.field(factory=JobConfig)

    # Trainer configs.
    trainer: TrainerConfig = attrs.field(factory=TrainerConfig)

    model_parallel: ModelParallelConfig | None
    if USE_MEGATRON:
        # Megatron-Core configs
        model_parallel = attrs.field(factory=ModelParallelConfig)
    else:
        model_parallel = None

    # Checkpointer configs.
    checkpoint: CheckpointConfig = attrs.field(factory=CheckpointConfig)

    # Upload additional reproducibility artifacts to S3. Remotely saved jobs upload config.yaml independently.
    upload_reproducible_setup: bool = False

    def pretty_print(self, use_color: bool = False) -> str:
        return _pretty_print_attrs_instance(self, 0, use_color)

    def to_dict(self) -> dict[str, Any]:
        return attrs.asdict(self)


    def validate(self) -> None:
        """Validate that the config has all required fields."""

        # The broadcast below is the job's first world-size collective, so it is where the world NCCL
        # communicator actually gets built. Build it explicitly and under a deadline first, so a
        # cross-domain fabric fault reports itself here instead of hanging inside config validation
        # until an external reaper reclaims the allocation.
        distributed.ensure_world_communicator()

        # broadcast job.name across all ranks to make sure it is consistent
        # otherwise, unaligned job names leads unaligned path to save checkpoints
        job_name_tensor = torch.ByteTensor(bytearray(self.job.name, "utf-8")).cuda()
        distributed.broadcast(job_name_tensor, 0)
        self.job.name = job_name_tensor.cpu().numpy().tobytes().decode("utf-8")


        assert self.job.project != ""
        assert self.job.group != ""
        assert self.job.name != ""


def load_config(
    config_path: str,
    opts: list[str],
    enable_one_logger: bool = False,
    experiment_module: str | None = None,
) -> Config:
    from cosmos_framework.runtime.serialization import from_yaml, load_callable

    t1 = time.monotonic_ns()
    if config_path.endswith(".yaml"):
        if experiment_module is not None:
            raise ValueError("experiment_module is only supported for Python configs")
        config = from_yaml(config_path)
        # for registration of dataloaders, etc.
        _ = load_callable(config.__module__).make_config()

        from cosmos_framework.configs.base.config import override

        config = override(config, opts, remove_defaults=True)
    else:
        config = _load_py_config(config_path, opts, validate=False, experiment_module=experiment_module)

    if enable_one_logger:
        try:
            # pyrefly: ignore  # missing-import
            from cosmos_framework.callbacks.one_logger import override_one_logger_callback

            ol_t1 = time.monotonic_ns()
            config = override_one_logger_callback(config)
            ol_t2 = time.monotonic_ns()
            logging.debug(f"override_one_logger_callback: took {(ol_t2 - ol_t1) / 1e6:.2f}ms")
        except ImportError:
            pass

    if TRAINING:
        # Imported here for the same reason ``TrainerConfig.callbacks`` is declared under
        # TRAINING: the callback stack it pulls in is training-only.
        from cosmos_framework.callbacks.base import ensure_async_checkpoint_confirmation

        config = ensure_async_checkpoint_confirmation(config)

    t2 = time.monotonic_ns()
    logging.debug(f"total time to load config: {(t2 - t1) / 1e6:.2f}ms")
    return config


def _load_py_config(
    config_path: str,
    opts: list[str],
    validate: bool = True,
    experiment_module: str | None = None,
) -> Config:

    from cosmos_framework.configs.base.config import get_config_module, override

    t1 = time.monotonic_ns()
    config_module = get_config_module(config_path)
    t2 = time.monotonic_ns()
    logging.debug(f"get_config_module: took {(t2 - t1) / 1e6:.2f}ms")

    t1 = time.monotonic_ns()
    config_factory = importlib.import_module(config_module).make_config
    if experiment_module is None:
        config = config_factory()
    else:
        parameters = inspect.signature(config_factory).parameters
        accepts_experiment_module = "experiment_module" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        if not accepts_experiment_module:
            raise ValueError(
                f"{config_module}.make_config() does not accept experiment_module; "
                "remove --experiment-module or update make_config()"
            )
        config = config_factory(experiment_module=experiment_module)
    t2 = time.monotonic_ns()
    logging.debug(f"importlib.import_module: took {(t2 - t1) / 1e6:.2f}ms")

    t1 = time.monotonic_ns()
    config = override(config, opts)
    t2 = time.monotonic_ns()
    logging.debug(f"override: took {(t2 - t1) / 1e6:.2f}ms")

    if validate:
        t1 = time.monotonic_ns()
        config.validate()
        t2 = time.monotonic_ns()
        logging.debug(f"config.validate: took {(t2 - t1) / 1e6:.2f}ms")

    return config


def is_attrs_or_dataclass(obj) -> bool:
    """
    Check if the object is an instance of an attrs class or a dataclass.

    Args:
        obj: The object to check.

    Returns:
        bool: True if the object is an instance of an attrs class or a dataclass, False otherwise.
    """
    return is_dataclass(obj) or attr.has(type(obj))


def get_fields(obj):
    """
    Get the fields of an attrs class or a dataclass.

    Args:
        obj: The object to get fields from. Must be an instance of an attrs class or a dataclass.

    Returns:
        list: A list of field names.

    Raises:
        ValueError: If the object is neither an attrs class nor a dataclass.
    """
    if is_dataclass(obj):
        return [field.name for field in dataclass_fields(obj)]
    elif attr.has(type(obj)):
        return [field.name for field in attr.fields(type(obj))]
    else:
        raise ValueError("The object is neither an attrs class nor a dataclass.")


def override(config: Config, overrides: Optional[list[str]] = None, remove_defaults: bool = False) -> Config:
    """
    :param config: the instance of class `Config` (usually from `make_config`)
    :param overrides: list of overrides for config
    :return: the composed instance of class `Config`
    """
    # Store the class of the config for reconstruction after overriding.
    # config_class = type(config)

    def remove_defaults_filter(f, _):
        return f.name != "defaults"

    # Convert Config object to a DictConfig object
    config_dict = attrs.asdict(config, filter=remove_defaults_filter if remove_defaults else None)
    config_omegaconf = DictConfig(content=config_dict, flags={"allow_objects": True})
    # Enforce "--" separator between the script arguments and overriding configs.
    if overrides:
        if overrides[0] != "--":
            raise ValueError(
                f'Hydra config overrides must be separated with a "--" token. but got overrides={overrides}, and overrides[0]={overrides[0]}'
            )
        overrides = overrides[1:]
    # Use Hydra to handle overrides. Hydra's GlobalHydra and ConfigStore are
    # process-global; this function stores the caller's root config under the
    # fixed name "config" and then composes that name, so concurrent calls can
    # observe each other's root config or race GlobalHydra initialization.
    with _HYDRA_LOCK:
        cs = ConfigStore.instance()
        cs.store(name="config", node=config_omegaconf)
        if not GlobalHydra().is_initialized():
            with initialize(version_base=None):
                config_omegaconf = compose(config_name="config", overrides=overrides)
                OmegaConf.resolve(config_omegaconf)
        else:
            config_omegaconf = compose(config_name="config", overrides=overrides)
            OmegaConf.resolve(config_omegaconf)

    def config_from_dict(ref_instance: Any, kwargs: Any) -> Any:
        """
        Construct an instance of the same type as ref_instance using the provided dictionary or data or unstructured data

        Args:
            ref_instance: The reference instance to determine the type and fields when needed
            kwargs: A dictionary of keyword arguments to use for constructing the new instance or primitive data or unstructured data

        Returns:
            Any: A new instance of the same type as ref_instance constructed using the provided kwargs or the primitive data or unstructured data

        Raises:
            AssertionError: If the fields do not match or if extra keys are found.
            Exception: If there is an error constructing the new instance.
        """
        is_type = is_attrs_or_dataclass(ref_instance)
        if not is_type:
            return kwargs
        else:
            ref_fields = set(get_fields(ref_instance))
            assert isinstance(kwargs, dict) or isinstance(kwargs, DictConfig), (
                "kwargs must be a dictionary or a DictConfig"
            )
            keys = set(kwargs.keys())

            # ref_fields must equal to or include all keys
            extra_keys = keys - ref_fields
            assert ref_fields == keys or keys.issubset(ref_fields), (
                f"Fields mismatch: {ref_fields} != {keys}. Extra keys found: {extra_keys} \n \t when constructing {type(ref_instance)} with {keys}"
            )

            resolved_kwargs: Dict[str, Any] = {}
            for f in keys:
                resolved_kwargs[f] = config_from_dict(getattr(ref_instance, f), kwargs[f])
            try:
                new_instance = type(ref_instance)(**resolved_kwargs)
            except Exception as e:
                log.error(f"Error when constructing {type(ref_instance)} with {resolved_kwargs}")
                log.error(e)
                raise e
            return new_instance

    config = config_from_dict(config, config_omegaconf)

    return config


def get_config_module(config_file: str) -> str:
    if not config_file.endswith(".py"):
        log.error("Config file cannot be specified as module.")
        log.error("Please provide the path to the Python config file (relative to the Cosmos Framework root).")
    # Convert to importable module format.
    config_module = config_file.replace("/", ".").replace(".py", "")
    if importlib.util.find_spec(config_module) is None:
        raise ValueError(f"Cosmos Framework config module ({config_module}) not found.")
    return config_module


def import_module(full_module_name: str, reload: bool = False):
    """
    Import a module by name.

    Args:
        full_module_name: The fully qualified name of the module to import.
        reload: If True, reload the module if it's already imported.
    """
    if full_module_name in sys.modules and reload:
        importlib.reload(sys.modules[full_module_name])
    else:
        importlib.import_module(full_module_name)


FIRST_PARTY_IMPORT_ROOTS: tuple[str, ...] = ("projects", "imaginaire")


def missing_third_party_dependency(
    error: ModuleNotFoundError, first_party_roots: tuple[str, ...] = FIRST_PARTY_IMPORT_ROOTS
) -> str | None:
    """Return the absent third-party distribution behind ``error``, or None when the failure must propagate.

    Args:
        error: The import failure raised while importing a config module.
        first_party_roots: Top-level package names that belong to this repository.

    Returns:
        The top-level name of the absent module when it is third-party. None when the missing name is
        empty or first-party: a broken in-repo import is a real bug, not an uninstalled optional wheel.
    """
    missing = (error.name or "").split(".")[0]
    if not missing or missing in first_party_roots:
        return None
    return missing


# The default call returns None, as before ``skip_missing_third_party`` existed; only an explicit True
# returns the skipped modules.
@overload
def import_all_modules_from_package(
    package_path: str,
    reload: bool = False,
    skip_underscore: bool = True,
    skip_tests: bool = False,
    *,
    skip_missing_third_party: Literal[False] = False,
) -> None: ...


@overload
def import_all_modules_from_package(
    package_path: str,
    reload: bool = False,
    skip_underscore: bool = True,
    skip_tests: bool = False,
    *,
    skip_missing_third_party: Literal[True],
) -> dict[str, str]: ...


@overload
def import_all_modules_from_package(
    package_path: str,
    reload: bool = False,
    skip_underscore: bool = True,
    skip_tests: bool = False,
    *,
    skip_missing_third_party: bool,
) -> dict[str, str] | None: ...


def import_all_modules_from_package(
    package_path: str,
    reload: bool = False,
    skip_underscore: bool = True,
    skip_tests: bool = False,
    *,
    skip_missing_third_party: bool = False,
) -> dict[str, str] | None:
    """
    Import all modules from the specified package path recursively.

    This function is typically used in conjunction with Hydra to ensure that all modules
    within a specified package are imported, which is necessary for registering configurations.

    Example usage:
    ```python
    import_all_modules_from_package("projects.cosmos.diffusion.v1.config.experiment", reload=True, skip_underscore=False)
    ```

    Args:
        package_path (str): The dotted path to the package from which to import all modules.
        reload (bool): Flag to determine whether to reload modules if they're already imported.
        skip_underscore (bool): If True, skips importing modules that start with an underscore.
        skip_tests (bool): If True, skips test_* and *_test files while still traversing packages.
        skip_missing_third_party (bool): If True, a module whose import raises ModuleNotFoundError for an
            absent third-party dependency (see ``missing_third_party_dependency``) is skipped, and a skipped
            package is not descended into. A missing first-party module, and any other ImportError, still
            propagates. Off by default: every import failure propagates.

    Returns:
        ``{module: absent dependency}`` for every module skipped when ``skip_missing_third_party`` is set;
        None when it is off, as before the flag existed.
    """
    log.critical(f"{'Reloading' if reload else 'Importing'} all modules from package {package_path}")
    package = importlib.import_module(package_path)
    package_directory = package.__path__
    skipped: dict[str, str] = {}

    def import_modules_recursively(directory: str, prefix: str) -> None:
        """
        Recursively imports or reloads all modules in the given directory.

        Args:
            directory (str): The file system path to the current package directory.
            prefix (str): The module prefix (e.g., 'projects.cosmos.diffusion.v1.config').
        """
        for _, module_name, is_pkg in pkgutil.iter_modules([directory]):
            if skip_underscore and module_name.startswith("_"):
                log.debug(f"Skipping module {module_name} as it starts with an underscore")
                continue

            if skip_tests and not is_pkg and (module_name.startswith("test_") or module_name.endswith("_test")):
                log.debug(f"Skipping test module {module_name}")
                continue

            full_module_name = f"{prefix}.{module_name}"
            log.debug(f"{'Reloading' if reload else 'Importing'} module {full_module_name}")

            if skip_missing_third_party:
                try:
                    import_module(full_module_name, reload=reload)
                except ModuleNotFoundError as error:
                    dependency = missing_third_party_dependency(error)
                    if dependency is None:
                        raise
                    log.debug(f"Skipping module {full_module_name}: absent third-party dependency {dependency}")
                    skipped[full_module_name] = dependency
                    continue  # an unimportable package registers nothing below it either
            else:
                import_module(full_module_name, reload=reload)

            if is_pkg:
                sub_package_directory = os.path.join(directory, module_name)
                import_modules_recursively(sub_package_directory, full_module_name)

    for directory in package_directory:
        import_modules_recursively(directory, package_path)
    return skipped if skip_missing_third_party else None


_EXPLICIT_EXPERIMENT_MODULES: tuple[str, ...] = (
)


@attrs.define(slots=False)
class TrainingConfig(Config):
    """Root executor binding for the Trainer / Pipeline / Executor assembly."""

    executor: LazyDict | None = None


@attrs.define(slots=False)
class Cosmos3Config(TrainingConfig):
    defaults: List[Any] = attrs.field(
        factory=lambda: [
            "_self_",
            {"model": "mot_fsdp"},
            {"data_train": None},
            {"data_val": None},
            {"optimizer": "adamw"},
            {"scheduler": "lambdacosine"},
            {"checkpoint": "s3"},
            {"callbacks": ["basic", "optimization", "job_monitor", "generation"]},
            {"ema": "power"},
            {"tokenizer": "wan2pt2_tokenizer"},
            {"lidar_tokenizer": None},  # Optional: second vision VAE for joint camera + LiDAR
            {"radar_tokenizer": None},  # Optional: polar radar/map VAE
            {"sound_tokenizer": None},  # Optional: for audio-video generation
            {"cluster": "gcp_iad_gb200"},
            {"vlm_config": None},
            {"ckpt_type": "dcp"},
            {"experiment": None},
        ]
    )


def apply_training_root_defaults(config: Cosmos3Config, *, group: str = "debug") -> None:
    """Stamp the job/trainer defaults of a training root built by ``make_config``.

    Downstream roots that subclass ``Cosmos3Config`` (e.g. posttrain's ``build_root``) call this so their
    stamps cannot drift from the framework root; ``group`` is the only stamp that varies.

    Args:
        config: The freshly constructed root to stamp in place.
        group: The ``job.group`` value.
    """
    # Specifying values through instances of attrs
    config.job.project = "cosmos3_vfm"
    config.job.group = group
    config.job.name = "delete_${now:%Y-%m-%d}_${now:%H-%M-%S}"

    config.trainer.type = Trainer
    config.trainer.straggler_detection.enabled = False
    config.trainer.max_iter = 400_000
    config.trainer.logging_iter = 20
    config.trainer.validation_iter = 100
    config.trainer.run_validation = False
    config.trainer.callbacks = None
    # cuDNN picks conv algorithms heuristically instead of benchmarking each new conv shape: with variable-shape
    # packed batches, a shape first seen mid-run would otherwise stall its step and flush the allocator cache.
    config.trainer.cudnn.benchmark = False
    # Inductor fuses norm-backward reductions without guarding on the token count, so packed batches whose token
    # count crosses one of its size thresholds do not recompile the transformer block.
    config.trainer.compile_config.mix_order_reduction_non_strict_mode = True

    config.upload_reproducible_setup = False


def register_config_groups() -> None:
    """Register the framework's default options for these ``Cosmos3Config.defaults`` groups: ``model``,
    ``checkpoint``, ``ckpt_type``, ``optimizer``, ``scheduler``, ``callbacks``, ``tokenizer``,
    ``lidar_tokenizer``, ``radar_tokenizer``, ``sound_tokenizer``, ``ema``, ``cluster`` and ``vlm_config``.

    It registers no ``data_train`` / ``data_val`` options (their modules register them) and no
    ``experiment`` options (see ``register_experiment_catalog``).

    Idempotent: repeating a ConfigStore registration overwrites the same nodes.
    """
    from cosmos_framework.configs.base.defaults.callbacks import register_callbacks
    from cosmos_framework.configs.base.defaults.checkpointer import (
        register_checkpoint,
        register_ckpt_type,
    )
    from cosmos_framework.configs.base.defaults.cluster import register_cluster
    from cosmos_framework.configs.base.defaults.ema import register_ema

    # from projects.cosmos3.cosmos3.configs.base.defaults.data import register_data
    from cosmos_framework.configs.base.defaults.model import register_model
    from cosmos_framework.configs.base.defaults.optimizer import register_optimizer, register_scheduler
    from cosmos_framework.configs.base.defaults.reasoner import register_vlm
    from cosmos_framework.configs.base.defaults.tokenizer import (
        register_sound_tokenizer,
        register_tokenizer,
    )

    # Call this function to register config groups for advanced overriding. the order follows the default config groups
    # register_data()
    register_model()
    register_checkpoint()
    register_ckpt_type()
    register_optimizer()
    register_scheduler()
    register_callbacks()
    register_tokenizer()
    register_sound_tokenizer()
    register_ema()
    register_cluster()
    register_vlm()


def register_experiment_catalog(
    experiment_module: str | None = None, *, skip_missing_third_party: bool = False
) -> dict[str, str]:
    """Register the generator experiment catalog, or only ``experiment_module`` when given.

    Args:
        experiment_module: A single experiment module to import instead of the whole catalog.
        skip_missing_third_party: Forwarded to the catalog walk (``import_all_modules_from_package``);
            the explicit namespace-package modules and ``experiment_module`` are always imported strictly.

    Returns:
        ``{module: absent dependency}`` for every catalog module skipped; empty when nothing was skipped.
    """
    skipped: dict[str, str] = {}
    # Experiment configs are defined in the experiment folder. Production
    # launchers register all of them; focused config tests can register only the
    # experiment they compose instead of importing hundreds of unrelated files.
    if experiment_module is None:
        if skip_missing_third_party:
            skipped = import_all_modules_from_package(
                "cosmos_framework.configs.base.experiment",
                reload=True,
                skip_tests=True,
                skip_missing_third_party=True,
            )
        else:
            import_all_modules_from_package(
                "cosmos_framework.configs.base.experiment", reload=True, skip_tests=True
            )
        # Family roots that are intentionally namespace packages are not
        # visible to pkgutil.iter_modules(), so register their VFM recipes
        # explicitly without exposing the rest of those family subtrees.
        for module in _EXPLICIT_EXPERIMENT_MODULES:
            import_module(module, reload=True)
    else:
        import_module(experiment_module, reload=True)
    return skipped


def make_config(experiment_module: str | None = None) -> Cosmos3Config:
    c = Cosmos3Config(
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
    )

    apply_training_root_defaults(c)
    register_config_groups()
    register_experiment_catalog(experiment_module)
    return c


def _yaml_pipeline_target_key(target: Any) -> str:
    """A pipeline/executor target as the module path it would have in the released package.

    Serialized documents carry the string form (``convert_target_to_string``); a document written by one checkout and
    read by another differs only in the ``projects.cosmos3.`` prefix of the monorepo, which the key drops.
    """
    from cosmos_framework.configs.core.registry import convert_target_to_string

    name = target if isinstance(target, str) else convert_target_to_string(target)
    return name.removeprefix("projects.cosmos3.")


def _yaml_executor_declarations() -> dict[str, Any]:
    """The executor declaration of every registered pipeline preset, keyed by its pipeline target.

    The MoT preset and the Interactive distillation presets (DMD2-RF, discrete consistency) each pair a pipeline with
    the executor that owns its training policy; a YAML document selects the pair through its ``model._target_``.
    """
    from cosmos_framework.configs.base.defaults.interactive_model import (
        FSDP_DISCRETE_CONSISTENCY_RF_MODEL,
        FSDP_DMD2_RF_MODEL,
    )
    from cosmos_framework.configs.base.defaults.model import MOT_FSDP_CONFIG

    declarations: dict[str, Any] = {}
    for preset in (MOT_FSDP_CONFIG, FSDP_DMD2_RF_MODEL, FSDP_DISCRETE_CONSISTENCY_RF_MODEL):
        executor = preset.get("executor")
        if executor is not None:
            declarations[_yaml_pipeline_target_key(preset["model"]["_target_"])] = executor
    return declarations


def assemble_yaml_training_config(config: Cosmos3Config) -> Cosmos3Config:
    """Bind the existing executor and padding provider after the original typed boundary."""
    # Keep model/default imports at assembly time, after the entry's original
    # raw merge, job setup, resolution and typed-default expansion.
    from cosmos_framework.configs.base.defaults.callbacks import BASIC_CALLBACKS
    from cosmos_framework.configs.core.registry import locate

    declarations = _yaml_executor_declarations()
    declaration = declarations.get(_yaml_pipeline_target_key(config.model.get("_target_") or ""))
    if declaration is None:
        raise ValueError(
            f"Package YAML executor assembly requires a registered pipeline target (one of {sorted(declarations)})."
        )
    if config.model.get("executor_config") is not None:
        raise ValueError("Package YAML executor policy must be bound by the root executor configuration.")

    overlay = config.executor
    if overlay is not None:
        if _yaml_pipeline_target_key(overlay.get("_target_", declaration["_target_"])) != _yaml_pipeline_target_key(
            declaration["_target_"]
        ):
            raise ValueError("Package YAML executor assembly requires the pipeline preset's own executor target.")
        if overlay.get("_recursive_", False) is not False:
            raise ValueError("Package YAML executor assembly preserves _recursive_=False.")

    # The entry already resolved the root and overlay. Materialize only the new
    # declaration's model.config links without interpreting their source values again.
    model_values = OmegaConf.to_container(config.model.config, resolve=False)
    executor = OmegaConf.merge(declaration, {})

    def bind_fields(node: DictConfig) -> None:
        prefix = "${model.config."
        for name, value in node.items_ex(resolve=False):
            if node is executor.config and name in ("spatial_loss", "caption_auxiliary"):
                # Executor-only policy: preserve its typed default, then apply the
                # explicit executor overlay below instead of linking model.config.
                continue
            if isinstance(value, DictConfig) and not OmegaConf.is_interpolation(node, name):
                bind_fields(value)
            else:
                if isinstance(value, DictConfig):
                    value = OmegaConf.to_container(value, resolve=False)
                if not isinstance(value, str) or not value.startswith(prefix) or not value.endswith("}"):
                    raise ValueError("Package YAML executor declaration requires model.config field links.")
                source_value: Any = model_values
                for part in value[len(prefix) : -1].split("."):
                    source_value = source_value[part]
                node[name] = source_value

    bind_fields(executor.config)
    executor = OmegaConf.merge(executor, overlay if overlay is not None else {})
    config.model.executor_config = OmegaConf.to_container(executor.config, resolve=False)
    config.executor = executor

    callbacks = config.trainer.callbacks
    callback_configs = callbacks.values() if isinstance(callbacks, (dict, DictConfig)) else callbacks or ()
    for callback in callback_configs:
        if isinstance(callback, (dict, DictConfig)) and callback.get("_target_") in (
            BASIC_CALLBACKS["sequence_packing_padding"]["_target_"],
            "cosmos_framework.callbacks.sequence_packing_padding.SequencePackingPadding",
        ):
            # Resolve the existing provider during instantiation so serialized
            # configs retain a callable binding rather than a state snapshot.
            callback.setdefault(
                "get_padding_stats",
                L(locate)(name="cosmos_framework.runtime.manifests.mot.get_padding_stats"),
            )
    return config
