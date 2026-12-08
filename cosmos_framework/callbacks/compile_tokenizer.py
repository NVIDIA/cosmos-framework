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

"""Training callback that defers AOT compilation of the VAE tokenizer.

The actual compilation logic lives in
:meth:`~projects.cosmos3.cosmos3.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface.compile_encode`.
This module provides a :class:`CompileTokenizer` callback that invokes it
at the right point during training (after ``compile_after_iterations``
steps, to avoid NCCL timeouts during CUDA/cuDNN warm-up).

Typical config usage
--------------------
.. code-block:: python

    CompileTokenizer(
        enabled=True,
        compile_after_iterations=3,
        warmup_resolutions=["256", "480", "720"],
        warmup_shapes_hw=[(352, 640), (480, 640)],
    )
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase


class CompileTokenizer(Callback):
    """Training callback that defers AOT compilation of the VAE tokenizer.

    Hooks into ``on_training_step_start``.  On the
    ``compile_after_iterations``-th step it calls
    ``Wan2pt2VAEInterface.compile_encode`` to compile and load all chunk
    variants.  Every subsequent step is a no-op.
    """

    def __init__(
        self,
        enabled: bool = False,
        compile_after_iterations: int = 3,
        warmup_resolutions: Sequence[str] | None = None,
        backend: Literal["cudagraphs", "inductor"] = "inductor",
        mode: Literal["reduce-overhead", "max-autotune"] | None = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = False,
        warmup_shapes_hw: Sequence[tuple[int, int]] | None = None,
        image_only: bool = False,
    ) -> None:
        """
        Args:
            enabled: Master switch.  When ``False`` the callback is a
                complete no-op and no compilation occurs.
            compile_after_iterations: How many training steps to skip
                before triggering compilation.  The default (3) lets CUDA
                context setup and Transformer compilation finish first.
            warmup_resolutions: Resolution keys (e.g. ``["256", "480", "720"]``)
                to AOT-compile.  Should include every resolution used in
                training.  Must be a non-empty list when *enabled* is ``True``.
            warmup_shapes_hw: Additional pixel ``(height, width)`` shapes to
                compile alongside the resolution buckets. Forwarded only when
                configured, for compatibility with other tokenizer interfaces.
            image_only: Compile only the first-frame variants for image-only runs.
                Forwarded only when enabled, for compatibility with other tokenizer interfaces.
        """
        super().__init__()
        self.enabled: bool = enabled
        self.compile_after_iterations: int = compile_after_iterations
        self.skip_counter: int = 0
        # Hydra can coerce numeric-looking CLI values such as ``"256"`` to
        # integers after launcher shell parsing. Resolution lookup tables use
        # string keys, so normalize them at the callback boundary.
        self.warmup_resolutions: Sequence[str] | None = (
            None if warmup_resolutions is None else [str(resolution) for resolution in warmup_resolutions]
        )
        # OmegaConf represents nested tuples as lists; restore immutable pairs.
        self.warmup_shapes_hw: list[tuple[int, int]] | None = (
            None if warmup_shapes_hw is None else [(height, width) for height, width in warmup_shapes_hw]
        )
        self.backend: Literal["cudagraphs", "inductor"] = backend
        self.mode: Literal["reduce-overhead", "max-autotune"] | None = mode
        self.fullgraph: bool = fullgraph
        self.dynamic: bool = dynamic
        self.image_only: bool = image_only

        if self.enabled:
            if self.warmup_resolutions is None:
                raise ValueError("warmup_resolutions must be provided when enabled, got None")
            if len(self.warmup_resolutions) == 0:
                raise ValueError("warmup_resolutions must be a non-empty list when enabled, got an empty list")

    def on_training_step_start(
        self, model: PipelineBase, data_batch: dict[str, torch.Tensor], iteration: int = 0
    ) -> None:
        """Called at the start of every training step.

        On the ``compile_after_iterations``-th call, triggers AOT compilation
        via ``tokenizer.compile_encode``.

        Args:
            model: The PipelineBase whose ``tokenizer_vision_gen`` will be compiled.
            data_batch: Current training batch (unused, required by Callback API).
            iteration: Current training iteration (unused; we track our own counter
                via ``skip_counter`` because this callback may be registered after
                iteration 0).
        """
        if not self.enabled:
            return

        tokenizer = model.tokenizer_vision_gen

        if isinstance(tokenizer, torch.jit.ScriptModule):
            log.critical(
                f"The Tokenizer model {type(tokenizer)} is a JIT model, "
                "which is not compilable. The Tokenizer will not be compiled.",
                rank0_only=False,
            )
            self.enabled = False
            return

        if self.skip_counter == self.compile_after_iterations:
            if self.warmup_resolutions is not None:
                extra_kwargs: dict[str, list[tuple[int, int]] | bool] = {}
                if self.warmup_shapes_hw is not None:
                    extra_kwargs["warmup_shapes_hw"] = self.warmup_shapes_hw
                if self.image_only:
                    extra_kwargs["image_only"] = True
                tokenizer.compile_encode(
                    self.warmup_resolutions,
                    output_dir=self.config.job.path_local,
                    backend=self.backend,
                    mode=self.mode,
                    fullgraph=self.fullgraph,
                    dynamic=self.dynamic,
                    **extra_kwargs,
                )

        self.skip_counter += 1
