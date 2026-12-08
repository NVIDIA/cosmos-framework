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

"""Process-level launch: runtime init (extracted from ImaginaireTrainer.__init__), seeding, watchdog, compile options."""

import os
import random
from typing import Any

import numpy as np
import torch
import torch._inductor.config
import torch.distributed as dist

from cosmos_framework.configs.core.flags import INTERNAL
from cosmos_framework.configs.core.lazy import LazyConfig
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.launch.context_managers import distributed_init
from cosmos_framework.runtime.launch.one_logger.one_logger_utils import (
    initialize_one_logger_from_imaginaire_config,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.logging.color import Color

try:
    from megatron.core import parallel_state

    USE_MEGATRON = True
except ImportError:
    USE_MEGATRON = False


# ---- imaginaire/utils/misc.py: print_environ_variables, set_random_seed, timeout_handler, set_torch_compile_options ----
def print_environ_variables(env_vars: list[str]) -> None:
    """Print a specific list of environment variables.

    Args:
        env_vars (list[str]): List of specified environment variables.
    """
    for env_var in env_vars:
        if env_var in os.environ:
            log.info(f"Environment variable {Color.green(env_var)}: {Color.yellow(os.environ[env_var])}")
        else:
            log.warning(f"Environment variable {Color.green(env_var)} not set!")


def set_random_seed(seed: int, by_rank: bool = False) -> None:
    """Set random seed. This includes random, numpy, Pytorch.

    Args:
        seed (int): Random seed.
        by_rank (bool): if true, each GPU will use a different random seed.
    """
    if by_rank:
        seed += distributed.get_rank()
    log.info(f"Using random seed {seed}.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # sets seed on the current CPU & all GPUs


def timeout_handler(timeout_period: float, signum: int, frame: int) -> None:
    # What to do when the process gets stuck. For now, we simply end the process.
    error_message = f"Timeout error: more than {timeout_period} seconds passed since the last iteration."
    if distributed.is_rank0():
        import wandb

        wandb.alert(title="Timeout error!", text=error_message, level=wandb.AlertLevel.ERROR)
    raise TimeoutError(error_message)


def set_torch_compile_options(
    recompile_limit: int = 8, use_duck_shape: bool = True, mix_order_reduction_non_strict_mode: bool = False
):
    """
    Set some of the torch compile config options. The default values of arguments are default config values in PyTorch as of 2.10 version.
    The value recompile_limit=32 is useful for Wan Tokenizer encoding compilation, as the standard value of 8 can easily overflow.
    The value of use_duck_shape=False is useful for Cosmos3 MoT training to reduce recompilations.

    Args:
        recompile_limit (int): Controls the maximum number of cache entries with a guard on same ID_MATCH'd object.
        use_duck_shape (bool): This flag changes whether we should use the same symbolic variable to represent input sizes that are the same
        mix_order_reduction_non_strict_mode (bool): Fuse mixed-order reductions without the size checks that guard on
            dynamic sizes and so cause recompiles. Only set when True; the PyTorch default is False. Skipped with a
            warning when the installed inductor does not have the option.
    """
    try:
        # PyTorch >= 2.7
        torch._dynamo.config.recompile_limit = recompile_limit
        torch.fx.experimental._config.use_duck_shape = use_duck_shape
    except AttributeError:
        try:
            torch._dynamo.config.cache_size_limit = recompile_limit
            torch.fx.experimental._config.use_duck_shape = use_duck_shape
        except AttributeError as e:
            log.warning("torch.compile is not available due to missing config options.")
            raise e
    if mix_order_reduction_non_strict_mode:
        # Older PyTorch builds (e.g. the one in the deprecated cosmos-framework_v11.2.6 image) lack the option, and inductor's
        # config raises AttributeError when an unknown option is set. It only avoids recompiles, so skip it and say so.
        if hasattr(torch._inductor.config.triton, "mix_order_reduction_non_strict_mode"):
            torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True
        else:
            torch_version = getattr(torch, "__version__", "unknown")
            log.warning(
                "trainer.compile_config.mix_order_reduction_non_strict_mode=True is skipped: "
                f"torch._inductor.config.triton has no such option in PyTorch {torch_version}. The option only avoids "
                "recompiles under torch.compile (speed-only), so training continues without it."
            )


# ---- imaginaire/trainer.py: ImaginaireTrainer.__init__ lines 116-180 (process-level init), extracted ----
def init_runtime(config) -> None:
    """Distributed/megatron init, job dir + config dump, logging, seeding, cudnn, one_logger. Called by the entry
    immediately before Trainer(config); statement order is that of ImaginaireTrainer.__init__."""
    # Set up the distributed computing environment.
    with distributed_init():
        distributed.init()
        # Set up parallel states.
        if USE_MEGATRON:
            # Only MCore models shard through Megatron's process groups. Other backends build their own
            # device meshes, so they get size-1 Megatron groups for the shared utilities that query them.
            model_parallel_kwargs: dict[str, Any] = {"create_gloo_process_groups": False}
            if config.trainer.distributed_parallelism == "mcore":
                model_parallel_kwargs.update(
                    pipeline_model_parallel_size=config.model_parallel.pipeline_model_parallel_size,
                    tensor_model_parallel_size=config.model_parallel.tensor_model_parallel_size,
                    context_parallel_size=config.model_parallel.context_parallel_size,
                    expert_model_parallel_size=config.model_parallel.expert_model_parallel_size,
                    expert_tensor_parallel_size=config.model_parallel.expert_tensor_parallel_size,
                )
            parallel_state.initialize_model_parallel(**model_parallel_kwargs)

    # Create the local job directory, save the config file, and pipe to a local log.
    if distributed.is_rank0():
        os.makedirs(config.job.path_local, exist_ok=True)
        # Save the config as .pkl for reproducibility.
        LazyConfig.save_pkl(config, f"{config.job.path_local}/config.pkl")
        # Save the config as .yaml for reading or parsing experiment hyperparameters.
        LazyConfig.save_yaml(config, f"{config.job.path_local}/config.yaml")
    dist.barrier()
    if INTERNAL:
        if distributed.is_rank0():
            log.init_loguru_file(f"{config.job.path_local}/stdout.log")
            # Print important environment variables and the effective config.
            log.info("Config:\n" + config.pretty_print(use_color=True))
        print_environ_variables(["TORCH_HOME", "IMAGINAIRE_OUTPUT_ROOT", "ENABLE_ONELOGGER"])
    else:
        print_environ_variables(["HF_HOME", "IMAGINAIRE_OUTPUT_ROOT"])
    # Set the random seed. If multi-GPU, different ranks are set with different seeds.
    set_random_seed(seed=config.trainer.seed, by_rank=True)
    # Initialize cuDNN.
    torch.backends.cudnn.deterministic = config.trainer.cudnn.deterministic
    torch.backends.cudnn.benchmark = config.trainer.cudnn.benchmark
