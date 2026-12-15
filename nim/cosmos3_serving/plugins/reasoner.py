# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1


from cosmos3_serving.configs.reasoner import ReasonerConfig


class ReasonerEndpointPlugin:
    name = "cosmos3_reasoner"
    required_tasks = ("generate",)

    def attach_router(self, app) -> None:
        from vllm.entrypoints.serve.instrumentator.health import health

        for path in ("/v1/health/live", "/v1/health/ready"):
            app.add_api_route(path, health, methods=["GET"])
        app.add_api_route("/v1/metadata", ReasonerConfig().api_metadata, methods=["GET"])

    async def init_state(self, engine_client, state, args) -> None:
        pass
