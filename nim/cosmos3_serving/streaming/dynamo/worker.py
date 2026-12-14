# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Cosmos worker entrypoint: add streaming HTTP routes to Dynamo's vLLM lifecycle."""

import asyncio
import inspect
import logging

logger = logging.getLogger(__name__)


async def run_worker(main, options):
    from fastapi import FastAPI

    from cosmos3_serving.streaming.rest_router import attach_rest_router
    from cosmos3_serving.streaming.ws_router import (
        attach_config_route,
        init_streaming_state,
    )

    from .bridge import RestWorker, endpoint_path

    original_runtime = main.create_runtime
    original_register = main.register_vllm_model
    runtime = None
    adapter = None
    endpoint_task = None
    endpoint_started = asyncio.Event()

    def create_runtime(*args, **kwargs):
        nonlocal runtime
        runtime, loop = original_runtime(*args, **kwargs)
        return runtime, loop

    async def register(*args, **kwargs):
        nonlocal adapter, endpoint_task
        bound = inspect.signature(original_register).bind(*args, **kwargs).arguments
        config = bound["config"]
        engine = bound["engine_client"]
        mode = getattr(config.disaggregation_mode, "value", config.disaggregation_mode)
        if mode != "agg" or config.route_to_encoder:
            raise ValueError(
                "Cosmos streaming requires an aggregated Dynamo worker with a local encoder"
            )
        if adapter is not None:
            raise RuntimeError("streaming registry was initialized more than once")
        path = endpoint_path(config.namespace, config.component)
        endpoint = runtime.endpoint(path)
        logger.info(
            "[Dynamo streaming] Attaching REST streaming to worker engine: "
            "endpoint=%s worker_id=%s",
            path,
            endpoint.connection_id(),
        )
        app = FastAPI()
        init_streaming_state(
            engine,
            app,
            max_sessions=options.max_sessions,
            max_video_segments=options.max_video_segments,
            idle_timeout_s=options.idle_timeout_s,
            rest_idle_timeout_s=options.rest_idle_timeout_s,
        )
        attach_config_route(app)
        attach_rest_router(app)
        adapter = RestWorker(app, endpoint.connection_id())
        main.shutdown_endpoints.append(endpoint)
        endpoint_task = asyncio.ensure_future(endpoint.serve_endpoint(adapter.handle))
        logger.info(
            "[Dynamo streaming] Worker REST handlers attached: endpoint=%s "
            "worker_id=%s model=%s max_sessions=%d max_video_segments=%d "
            "rest_idle_timeout_s=%s; session RPC serving scheduled",
            path,
            adapter.instance_id,
            app.state.openai_serving_streaming.model_name,
            options.max_sessions,
            options.max_video_segments,
            options.rest_idle_timeout_s,
        )
        endpoint_started.set()
        await original_register(*args, **kwargs)

    main.create_runtime = create_runtime
    main.register_vllm_model = register
    worker_task = asyncio.create_task(main.worker())
    started_task = asyncio.create_task(endpoint_started.wait())
    try:
        done, _ = await asyncio.wait(
            [worker_task, started_task], return_when=asyncio.FIRST_COMPLETED
        )
        if worker_task in done:
            await worker_task
            return
        done, _ = await asyncio.wait(
            [worker_task, endpoint_task], return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            await task
    finally:
        # Close persistent sessions while the engine is still available.
        if adapter is not None:
            await adapter.close()
        tasks = [
            task
            for task in (worker_task, started_task, endpoint_task)
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        main.create_runtime = original_runtime
        main.register_vllm_model = original_register


def main():
    import dynamo.vllm.main as upstream
    import uvloop

    from cosmos3_serving.configs.reasoner import StreamingSettings

    options = StreamingSettings()
    if options.enabled:
        logger.info(
            "[Dynamo streaming] Enabled; waiting for the vLLM worker engine "
            "before attaching the REST session registry"
        )
        uvloop.run(run_worker(upstream, options))
    else:
        upstream.main()


if __name__ == "__main__":
    main()
