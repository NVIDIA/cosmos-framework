# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""The Generator HTTP contract, served standalone or installed into another FastAPI app."""

import json
import logging
import shutil

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import Headers

from ...configs.generator import GeneratorConfig
from ..schemas import generator_api_models
from ..media import MediaDecoderUnavailableError, nvdec_load_error
from .mapping import (
    MISSING_MULTIVIEW_MESSAGE,
    MULTIVIEW_MODES,
    MULTIVIEW_MODES_MESSAGE,
    GuardrailViolationError,
    parse_response,
    prepare_request,
)

logger = logging.getLogger(__name__)

GUARDRAIL_ERROR_MESSAGE = (
    "Cosmos world foundation models are purpose-built for physical AI workflows. "
    "This request has been blocked by our AI guidelines."
)
_REASONER_ROUTES = {"/v1/chat/completions", "/v1/completions", "/v1/responses"}


def error(message: str, status: int, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": error_type, "code": status}},
    )


class TritonBackend:
    """Blocking client for the runtime's Triton model; FastAPI calls it from its thread pool."""

    MODEL = "Cosmos3"

    def __init__(self, config: GeneratorConfig):
        self.address = f"127.0.0.1:{config.server.triton_grpc_port}"
        self.timeout_s = config.server.request_timeout_s

    def infer(self, inputs):
        from pytriton.client import ModelClient

        with ModelClient(
            f"grpc://{self.address}", self.MODEL, init_timeout_s=1800, inference_timeout_s=self.timeout_s
        ) as client:
            return client.infer_sample(**inputs)

    def ready(self) -> bool:
        from tritonclient.grpc import InferenceServerClient

        try:
            with InferenceServerClient(self.address) as client:
                return client.is_server_ready(client_timeout=2) and client.is_model_ready(
                    self.MODEL, client_timeout=2
                )
        except Exception:
            return False


def readiness(backend):
    if backend.ready():
        return {"message": "Service is ready", "status": "ready"}
    return error("Service is starting or unhealthy", 503, "ServiceUnavailableError")


def install_routes(app: FastAPI, config: GeneratorConfig, backend) -> None:
    """Install ``POST /v1/infer`` with its validation, mapping, and error responses.

    ``backend`` provides blocking ``infer(inputs)`` and ``ready()`` methods.
    """

    request_model, response_model = generator_api_models(config.core.model_variant)

    def infer(request: request_model) -> response_model:
        if not backend.ready():
            return error("Service is starting or unhealthy", 503, "ServiceUnavailableError")
        inputs = prepare_request(request.root, config)
        request_dir = json.loads(inputs["request_json"].item())["request_dir"]
        try:
            return parse_response(request.root, backend.infer(inputs))
        except GuardrailViolationError:
            raise
        except Exception as exc:
            # Engine failures, including ValueError, are server errors, not client errors.
            raise RuntimeError("Generator inference failed") from exc
        finally:
            shutil.rmtree(request_dir, ignore_errors=True)

    def validation_error(_, exc) -> JSONResponse:
        # Name the multiview contract instead of the discriminator or the first missing field.
        body = getattr(exc, "body", None)
        if config.core.model_variant == "multiview" and isinstance(body, dict):
            if body.get("model_mode") not in MULTIVIEW_MODES:
                return error(MULTIVIEW_MODES_MESSAGE, 422, "UnprocessableEntityError")
            if body.get("multiview") is None:
                return error(MISSING_MULTIVIEW_MESSAGE, 422, "UnprocessableEntityError")
        if hasattr(exc, "errors"):
            message = "; ".join(
                f"{item['loc'][-1] if item['loc'] else 'request'}: {item['msg']}" for item in exc.errors()
            )
        else:
            message = str(exc)
        return error(message, 422, "UnprocessableEntityError")

    def policy_error(_, exc: GuardrailViolationError) -> JSONResponse:
        logger.info(
            "[GUARDRAIL_POLICY] decision=blocked guardrail=%s status_code=422",
            exc.guardrail,
            extra={
                "event": "guardrail_policy_decision",
                "policy_decision": "blocked",
                "guardrail": exc.guardrail,
                "status_code": 422,
            },
        )
        return error(GUARDRAIL_ERROR_MESSAGE, 422, "UnprocessableEntityError")

    def decoder_unavailable(_, exc: MediaDecoderUnavailableError) -> JSONResponse:
        # A deployment fault, not a malformed request: keep it out of 422.
        logger.error("Request media decode unavailable: %s", exc)
        return error(str(exc), 500, "InternalServerError")

    def internal_error(_, exc) -> JSONResponse:
        logger.error("Generator runtime failed", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal Server Error. Please see server logs for more details."},
        )

    def not_found(request, _) -> JSONResponse:
        route = f"{request.method} {request.url.path}"
        if request.url.path in _REASONER_ROUTES:
            message = (
                "The selected runtime is 'generator', which serves POST /v1/infer. "
                f"{route} requires a reasoner deployment."
            )
        else:
            message = (
                f"Route {route} was not found on the selected 'generator' runtime. "
                "This runtime serves POST /v1/infer."
            )
        return error(message, 404, "NotFoundError")

    app.add_api_route(
        "/v1/infer",
        infer,
        methods=["POST"],
        response_model=response_model,
        response_model_exclude_none=True,
        operation_id="generator_infer",
    )
    for exception in (RequestValidationError, ValidationError, ValueError):
        app.add_exception_handler(exception, validation_error)
    app.add_exception_handler(GuardrailViolationError, policy_error)
    app.add_exception_handler(MediaDecoderUnavailableError, decoder_unavailable)
    app.add_exception_handler(Exception, internal_error)
    app.add_exception_handler(404, not_found)
    app.add_middleware(_JsonContentTypeMiddleware)
    # Regenerate the schema if the host app has already built one.
    app.openapi_schema = None


class _JsonContentTypeMiddleware:
    """Reject non-JSON ``POST /v1/infer`` bodies before any host-app middleware sees them."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/v1/infer" and scope["method"] == "POST":
            headers = Headers(scope=scope)
            has_body = bool(headers.get("transfer-encoding")) or headers.get("content-length", "0") != "0"
            content_type = headers.get("content-type", "")
            if has_body and content_type.split(";", 1)[0].strip().lower() != "application/json":
                message = "Unsupported media type." if content_type else "Content-Type header is required."
                return await error(message, 415, "BadRequestError")(scope, receive, send)
        await self.app(scope, receive, send)


def create_app(config: GeneratorConfig, backend=None) -> FastAPI:
    """The standalone Generator API, backed by the runtime's Triton server by default."""
    backend = backend if backend is not None else TritonBackend(config)
    app = FastAPI(title=config.runtime.serving_name or "Cosmos3 Generator", version="1.0.0")
    install_routes(app, config, backend)
    if (nvdec_error := nvdec_load_error()) is not None:
        logger.warning(
            "NVDEC is unavailable (%s); H.264/HEVC/MPEG-4 video inputs will be rejected. "
            "Expose the host driver's video libraries with NVIDIA_DRIVER_CAPABILITIES=compute,utility,video.",
            nvdec_error,
        )

    @app.get("/v1/health/live")
    def live():
        return {"message": "Service is live", "status": "live"}

    @app.get("/health", include_in_schema=False)
    @app.get("/v1/health/ready")
    def ready():
        return readiness(backend)

    @app.get("/v1/metadata")
    def metadata():
        return {
            "checkpoint": config.model.checkpoint_label,
            "model_variant": config.core.model_variant,
            "model_type": "generator",
            "inference_endpoint": "/v1/infer",
        }

    return app
