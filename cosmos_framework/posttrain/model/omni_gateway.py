# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Thin model-service gateway to AsyncOmni; vLLM-Omni owns scheduling and workers."""

import asyncio
import json
import math
import multiprocessing
from contextlib import aclosing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from cosmos_framework.posttrain.config.model import ServingTopology


class OmniGateway:
    def __init__(self, engine: Any, *, timeout: float, replicas: int, gpus_per_replica: int = 1) -> None:
        self.engine = engine
        self.timeout = timeout
        self.replicas = replicas
        self.gpus_per_replica = gpus_per_replica
        self.failed = False
        self.pending: set[asyncio.Task[dict]] = set()
        self._close_task: asyncio.Task[None] | None = None

    @classmethod
    def start(
        cls,
        configuration: dict,
        *,
        pipeline: str,
        timeout: float,
        replicas: int,
        gpus_per_replica: int = 1,
        model_path: str | None = None,
        runtime_versions: tuple[str, str] = ("0.24.0", "0.24.0"),
    ) -> "OmniGateway":
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Omni timeout must be finite and positive")
        for package, expected in zip(("vllm", "vllm-omni"), runtime_versions, strict=True):
            if version(package).split("+", 1)[0] != expected:
                raise RuntimeError(f"Native Omni serving requires {package}=={expected}")
        # Omni creates wake Events before forcing spawn for its workers. Select
        # the same context first so their SemLocks can cross that process boundary.
        multiprocessing.set_start_method("spawn", force=True)
        import torch
        from vllm_omni.entrypoints.async_omni import AsyncOmni

        ServingTopology(replicas=replicas, gpus_per_replica=gpus_per_replica).validate_devices(
            torch.cuda.device_count()
        )
        with TemporaryDirectory(prefix="model-omni-") as directory:
            # Omni enriches Diffusers metadata even for custom pipelines. Keep
            # that descriptor private; workers load the unchanged native paths.
            (Path(directory) / "model_index.json").write_text(json.dumps({"_class_name": pipeline}))
            # Current Omni accepts a flat deploy config; pinned older runtimes
            # still use stage_args. Preserve each caller's explicit schema.
            config_argument = "deploy_config" if "stages" in configuration else "stage_configs_path"
            path = Path(directory) / "stages.json"
            path.write_text(json.dumps(configuration))
            engine = AsyncOmni(
                model=model_path or directory,
                **{config_argument: str(path)},
                init_timeout=timeout,
                stage_init_timeout=timeout,
            )
        return cls(engine, timeout=timeout, replicas=replicas, gpus_per_replica=gpus_per_replica)

    def collective(self, method: str, *, args: tuple = ()) -> list[dict]:
        # One entry per replica. Older Omni returns every worker's payload;
        # current Omni returns rank 0's payload after checking rank statuses.
        # Multi-GPU extensions gather their own metadata in the latter case.
        results = self.engine.engine.collective_rpc(method, args=args, timeout=self.timeout)
        descriptions = []
        for result in results:
            if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list):
                result = result[0]
            if isinstance(result, list):
                if len(result) != self.gpus_per_replica or any(not isinstance(item, dict) for item in result):
                    raise RuntimeError(f"Omni {method} did not reach every rank of a replica")
                if any(item != result[0] for item in result):
                    raise RuntimeError(f"Omni rank metadata differs for {method}")
                result = result[0]
            elif self.gpus_per_replica != 1:
                raise RuntimeError(f"Omni {method} returned no per-rank metadata")
            if not isinstance(result, dict) or result.get("supported") is False or result.get("todo"):
                raise RuntimeError(f"Omni replica failed {method}")
            descriptions.append(result)
        if len(descriptions) != self.replicas:
            raise RuntimeError(f"Omni {method} did not reach every replica")
        return descriptions

    def startup_failed(self, error: BaseException) -> None:
        # Construction is synchronous and has not admitted any requests yet.
        self.failed = True
        try:
            self.engine.shutdown()
        except BaseException as cleanup_error:
            error.add_note(f"Omni startup cleanup failed: {type(cleanup_error).__name__}")

    async def generate(self, *, prompt: str, params: Any, result_key: str) -> tuple[str, dict]:
        if self.failed:
            raise RuntimeError("Omni engine is unavailable")
        request_id = uuid4().hex

        async def execute() -> dict:
            terminal = False
            try:
                result = None
                stream = self.engine.generate(
                    prompt={"prompt": prompt}, request_id=request_id, sampling_params_list=[params]
                )
                async with asyncio.timeout(self.timeout), aclosing(stream):
                    async for output in stream:
                        terminal = terminal or output.finished
                        if output.error is not None:
                            raise RuntimeError(f"Omni request failed: {output.error}")
                        if output.finished:
                            if result is not None:
                                raise RuntimeError("Omni returned multiple final outputs")
                            result = output.custom_output
                            if not isinstance(result, dict) or result_key not in result:
                                # Current Omni formats structured actions as a multimodal payload.
                                result = getattr(output, "multimodal_output", None)
                if not isinstance(result, dict) or result_key not in result:
                    raise RuntimeError(f"Omni returned no final {result_key} output")
                return result
            except BaseException as error:
                # Omni 0.24 abort only enqueues cancellation; it cannot confirm
                # that a timed-out replica stopped. Fence the pool on timeout.
                broken = isinstance(error, TimeoutError) or self.engine.errored
                if not terminal and not broken:
                    try:
                        await asyncio.wait_for(self.engine.abort(request_id), timeout=10)
                    except BaseException as cleanup_error:
                        broken = True
                        error.add_note(f"Omni abort did not complete: {type(cleanup_error).__name__}")
                if broken or self.engine.errored:
                    self.failed = True
                    try:
                        await self._close_engine()
                    except BaseException as cleanup_error:
                        error.add_note(f"Omni shutdown failed: {type(cleanup_error).__name__}")
                raise

        operation = asyncio.create_task(execute())
        self.pending.add(operation)
        try:
            return request_id, await asyncio.shield(operation)
        except asyncio.CancelledError:
            # Keep the caller's session lock held until execution settles. Even
            # repeated HTTP cancellation must not allow another history mutation.
            while not operation.done():
                try:
                    await asyncio.shield(operation)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not operation.cancelled():
                operation.exception()
            raise
        finally:
            self.pending.discard(operation)

    async def _close_engine(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(asyncio.to_thread(self.engine.shutdown))
        await asyncio.shield(self._close_task)

    async def close(self) -> None:
        self.failed = True
        if self.pending:
            await asyncio.gather(*self.pending, return_exceptions=True)
        await self._close_engine()
