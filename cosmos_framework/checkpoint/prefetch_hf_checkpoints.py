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

"""Pre-download all HF models used by the cosmos3 CI."""

import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed

from cosmos_framework.checkpoint.loading import CheckpointDirHf, CheckpointHf

_MAX_WORKERS = 8


def _download(checkpoint: CheckpointHf) -> str:
    return checkpoint.download()


def _prefetch(checkpoints: list[CheckpointHf]) -> None:
    unique_checkpoints: dict[tuple[str, str], CheckpointHf] = {}
    for checkpoint in checkpoints:
        key = (type(checkpoint).__name__, checkpoint.model_dump_json(exclude={"metadata"}))
        unique_checkpoints.setdefault(key, checkpoint)

    if not unique_checkpoints:
        return

    failures: list[tuple[int, CheckpointHf, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(unique_checkpoints))) as executor:
        futures = {
            executor.submit(_download, checkpoint): (index, checkpoint)
            for index, checkpoint in enumerate(unique_checkpoints.values())
        }
        for future in as_completed(futures):
            index, checkpoint = futures[future]
            try:
                future.result()
            except Exception as error:
                failures.append((index, checkpoint, error))

    if failures:
        failures.sort(key=lambda failure: failure[0])
        details = "\n".join(
            f"- {type(checkpoint).__name__}({checkpoint.model_dump_json(exclude={'metadata'})}): "
            f"{type(error).__name__}: {error}"
            for _, checkpoint, error in failures
        )
        first_error = failures[0][2]
        raise RuntimeError(f"Failed to prefetch {len(failures)} Hugging Face checkpoints:\n{details}") from first_error


def prefetch_all() -> None:
    from cosmos_framework.checkpoint.registrations import register_checkpoints

    register_checkpoints()

    from cosmos_framework.inference.preprocessing.omni_requests import _CHECKPOINTS

    checkpoints: list[CheckpointHf] = [cfg.hf for cfg in _CHECKPOINTS.values()]

    from cosmos_framework.checkpoint.registrations import CHECKPOINTS, DATASETS

    checkpoints.extend(cfg.hf for cfg in itertools.chain(CHECKPOINTS.values(), DATASETS.values()))

    from cosmos_framework.checkpoint.loading import _CHECKPOINTS

    checkpoints.extend(cfg.hf for cfg in _CHECKPOINTS.values())

    checkpoints.extend(
        CheckpointDirHf(repository=repo, revision="main")
        for repo in [
            # 'imaginaire.auxiliary.guardrail.llamaGuard3.llamaGuard3',
            "meta-llama/Llama-Guard-3-8B",
            # 'cosmos_framework.inference.services.guardrails.qwen3guard.qwen3guard',
            "Qwen/Qwen3Guard-Gen-0.6B",
            # 'imaginaire.auxiliary.guardrail.video_content_safety_filter.vision_encoder',
            "google/siglip-so400m-patch14-384",
        ]
    )
    _prefetch(checkpoints)


def main() -> None:
    prefetch_all()


if __name__ == "__main__":
    main()
