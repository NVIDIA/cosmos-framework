# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Map validated public requests to the runtime's one-JSON tensor, and its outputs back."""

import base64
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from ...configs.generator import GeneratorConfig
from ..media import (
    MAX_TRANSFER_INPUT_BYTES,
    MAX_VIDEO_INPUT_BYTES,
    decode_media_input,
    probe_video,
    require_conditioning_frames,
    require_transfer_video,
    scratch_dir,
)
from ..multiview import (
    build_multiview_extra_args,
    is_multiview_request,
    staged_paths_in_output,
    unlink_staged_files,
)
from ..schemas import (
    SUPPORTED_RESOLUTIONS,
    TEMPORAL_COMPRESSION_FACTOR,
    TRANSFER_HINT_KEYS,
    BlurTransferCondition,
    Cosmos3ActionOutput,
    Cosmos3Response,
    EdgeTransferCondition,
    GeneratorRequest,
    MultiviewCosmos3Response,
    MultiviewOutput,
    VideoToVideoRequest,
)
from ..schemas.droid import (
    DROID_MODEL_VARIANTS,
    POLICY_DROID_IMAGE_HEIGHT,
    POLICY_DROID_IMAGE_WIDTH,
    apply_policy_droid_contract,
    build_policy_droid_extra_args,
)
from ..schemas.shapes import MAX_IMAGE_INPUT_BYTES, MAX_LIDAR_INPUT_BYTES
from .upsampling import UpsamplerRequestError, upsample_prompt

logger = logging.getLogger(__name__)

TRANSFER_VRAM_ERROR_MESSAGE = (
    "Transfer is not enabled for this deployment: the selected profile's VRAM "
    "headroom is below the transfer overhead. Use a larger GPU or a lower-VRAM "
    "profile, or set COSMOS3_RUNTIME__ALLOW_UNSAFE_TRANSFER=1 (may run out of memory)."
)
_ACTION_MODES = {"forward_dynamics", "policy", "inverse_dynamics"}
_PREDICTED_ACTION_MODES = {"policy", "inverse_dynamics"}
_IMAGE_MODES = {"image2video", "forward_dynamics", "policy"}
_UPSAMPLED_MODES = {"text2image", "text2video", "image2video"}
_BLOCKING_GUARDRAILS = {"blocklist", "qwen3guard", "siglip"}
MULTIVIEW_MODES = {"text2video", "image2video"}
MULTIVIEW_MODES_MESSAGE = (
    "Selected model variant 'multiview' supports text2video and image2video requests only."
)
MISSING_MULTIVIEW_MESSAGE = (
    "Selected model variant 'multiview' requires a multiview field; "
    "supply per-camera captions in multiview.views[].prompt."
)


class GuardrailViolationError(Exception):
    """Expected Generator policy rejection returned by the runtime."""

    def __init__(self, guardrail: str):
        super().__init__(f"Request blocked by {guardrail}")
        self.guardrail = guardrail


def prepare_request(request: GeneratorRequest, config: GeneratorConfig) -> dict[str, np.ndarray]:
    """Apply the variant contract, stage media once, and serialize one normalized request.

    The caller owns the returned ``request_dir`` and must remove it.
    """
    if getattr(request, "transfer", None) is not None and not config.transfer_allowed:
        raise ValueError(TRANSFER_VRAM_ERROR_MESSAGE)
    _apply_variant_contract(request, config)

    request_dir = tempfile.mkdtemp(dir=scratch_dir(_scratch_requirement(request)))
    try:
        if request.seed is None:
            request.seed = int(np.random.randint(1, 2**16, dtype="uint32"))
        input_path, image_size = _decode_input_reference(request, request_dir, config.runtime.allow_url_input)

        action_args = video_args = None
        if request.model_mode in _ACTION_MODES:
            width, height, action_args = _build_action_args(request, image_size, input_path, config)
        else:
            # vLLM-Omni sizes multiview output from its resolution and aspect ratio.
            width, height = (
                (None, None) if is_multiview_request(request) else SUPPORTED_RESOLUTIONS[request.resolution]
            )
            if getattr(request, "transfer", None) is not None:
                video_args = _build_transfer_args(
                    request,
                    input_path=input_path,
                    request_dir=request_dir,
                    width=width,
                    height=height,
                    allow_url_input=config.runtime.allow_url_input,
                )
            elif is_multiview_request(request):
                video_args = build_multiview_extra_args(
                    request,
                    request_dir=request_dir,
                    allow_url_input=config.runtime.allow_url_input,
                    max_image_input_bytes=MAX_IMAGE_INPUT_BYTES,
                    max_video_input_bytes=MAX_VIDEO_INPUT_BYTES,
                    max_lidar_input_bytes=MAX_LIDAR_INPUT_BYTES,
                )
            elif request.model_mode == "video2video":
                video_args = _build_v2v_args(request, input_path)

        if (
            config.prompt_upsampling.enabled
            and request.model_mode in _UPSAMPLED_MODES
            and not is_multiview_request(request)
        ):
            try:
                request.prompt = upsample_prompt(
                    request,
                    image_path=input_path if request.model_mode == "image2video" else "",
                    height=height,
                    width=width,
                    cfg=config.prompt_upsampling,
                )
            except Exception as exc:
                reason = str(exc) if isinstance(exc, UpsamplerRequestError) else type(exc).__name__
                logger.warning("Prompt upsampling failed (%s). Using the original prompt.", reason)

        normalized = {
            "model_mode": request.model_mode,
            "prompt": request.prompt or "",
            "negative_prompt": request.negative_prompt,
            "height": height,
            "width": width,
            "num_frames": int(request.num_frames),
            "num_inference_steps": int(request.num_inference_steps),
            # The runtime once received these as FLOAT32 tensors; keep their effective values.
            "guidance_scale": float(np.float32(request.guidance_scale)),
            "flow_shift": float(np.float32(request.flow_shift)),
            "seed": int(request.seed),
            "fps": float(np.float32(request.fps)),
            "request_dir": request_dir,
            "input_path": input_path,
            "action_args": action_args,
            "video_args": video_args,
        }
        encoded = json.dumps(normalized, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return {"request_json": np.array([encoded.encode("utf-8")], dtype=np.bytes_)}
    except Exception:
        shutil.rmtree(request_dir, ignore_errors=True)
        raise


def parse_response(request: GeneratorRequest, response: dict[str, np.ndarray]) -> Cosmos3Response:
    """Map the runtime's mode-independent outputs to the public response."""
    policy_tensor = response.get("policy_json")
    if policy_tensor is not None:
        try:
            policy = json.loads(policy_tensor.item())
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("backend returned an invalid policy decision") from exc
        if policy is not None:
            if (
                not isinstance(policy, dict)
                or policy.get("decision") != "blocked"
                or policy.get("guardrail") not in _BLOCKING_GUARDRAILS
            ):
                raise RuntimeError("backend returned an unknown policy decision")
            raise GuardrailViolationError(policy["guardrail"])

    media = response["media"].item().decode("utf-8")
    multiview_tensor = response.get("multiview_json")
    if is_multiview_request(request):
        if multiview_tensor is None:
            raise RuntimeError("multiview request produced no multiview output")
        return MultiviewCosmos3Response(multiview=_parse_multiview_output(multiview_tensor))
    if multiview_tensor is not None:
        try:
            raw_multiview = json.loads(multiview_tensor.item())
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("backend returned invalid multiview metadata") from exc
        if raw_multiview is not None:
            raise RuntimeError("backend returned multiview output for a non-multiview request")
    # The runtime returns generated media as a file path to keep it out of Triton.
    if media.startswith("/") and os.path.isfile(media):
        path = media
        try:
            media = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
        finally:
            os.unlink(path)
    action = _parse_action_output(request, response.get("action_json"))
    is_image = request.model_mode == "text2image"
    if is_image and not media:
        raise RuntimeError("text2image request produced no image output")
    if not is_image and not media and action is None:
        raise RuntimeError("video request produced no video or action output")
    return Cosmos3Response(
        b64_image=media if is_image else None,
        b64_video=media if media and not is_image else None,
        action=action,
    )


def _apply_variant_contract(request: GeneratorRequest, config: GeneratorConfig) -> None:
    """Enforce the deployed model variant's supported mode and fixed sampling settings."""
    variant = config.core.model_variant
    if is_multiview_request(request) and variant != "multiview":
        raise ValueError("multiview requests require a selected model variant of 'multiview'.")
    if variant == "multiview":
        if request.model_mode not in MULTIVIEW_MODES:
            raise ValueError(MULTIVIEW_MODES_MESSAGE)
        if not is_multiview_request(request):
            raise ValueError(MISSING_MULTIVIEW_MESSAGE)
        if getattr(request, "input_reference", None) is not None:
            raise ValueError("multiview requests do not accept top-level input_reference.")
        if getattr(request, "transfer", None) is not None:
            raise ValueError("multiview requests do not accept top-level transfer.")
        return
    mode = "action" if request.model_mode in _ACTION_MODES else request.model_mode
    if config.allowed_mode != "any" and mode != config.allowed_mode:
        raise ValueError(
            f"Selected model variant {variant!r} supports "
            f"{config.allowed_mode} requests only; received {mode}."
        )
    if variant in DROID_MODEL_VARIANTS:
        apply_policy_droid_contract(request, variant)
        return
    if request.model_mode == "policy" and request.action_params.observation is not None:
        raise ValueError(
            "action_params.observation requires model variant 'nano-droid'; "
            f"selected variant is {variant!r}. "
            "Start the server with COSMOS3_CORE__MODEL_VARIANT=nano-droid."
        )
    if config.default_steps is None:
        if config.default_flow_shift is not None and "flow_shift" not in request.model_fields_set:
            request.flow_shift = config.default_flow_shift
        return

    supplied = sorted({"num_inference_steps", "guidance_scale", "flow_shift"} & request.model_fields_set)
    if supplied:
        raise ValueError(
            f"Selected model variant {variant!r} supplies "
            f"fixed sampling fields; omit: {', '.join(supplied)}."
        )
    request.num_inference_steps = config.default_steps
    request.guidance_scale = 1.0
    request.flow_shift = config.default_flow_shift


def _decode_input_reference(request: GeneratorRequest, request_dir: str, allow_url: bool) -> tuple[str, tuple[int, int] | None]:
    reference = getattr(request, "input_reference", None)
    if reference is None:
        return "", None
    media_type = "image" if request.model_mode in _IMAGE_MODES else "video"
    decoded = decode_media_input(
        reference,
        media_type=media_type,
        temp_dir=request_dir,
        filename=f"input_{media_type}.{'png' if media_type == 'image' else 'mp4'}",
        allow_url=allow_url,
        max_bytes=MAX_VIDEO_INPUT_BYTES if media_type == "video" else None,
    )
    return decoded.path, decoded.image_size


def _scratch_requirement(request: GeneratorRequest) -> int:
    """Worst-case bytes staged under ``request_dir``: each decoded input at its size cap."""
    total = MAX_VIDEO_INPUT_BYTES if getattr(request, "input_reference", None) is not None else 0
    transfer = getattr(request, "transfer", None)
    if transfer is not None:
        total += len(transfer.enabled_hints) * MAX_TRANSFER_INPUT_BYTES
    multiview = getattr(request, "multiview", None)
    if is_multiview_request(request):
        total += len(multiview.views) * MAX_VIDEO_INPUT_BYTES
        if multiview.output_modality == "camera_lidar":
            total += MAX_LIDAR_INPUT_BYTES
            if multiview.lidar.condition is not None:
                total += MAX_LIDAR_INPUT_BYTES
        if request.model_mode == "image2video":
            # A vision input may be a video, staged in full before its first frame.
            total += len(multiview.views) * max(MAX_IMAGE_INPUT_BYTES, MAX_VIDEO_INPUT_BYTES)
    return total


def _path_or_b64_media(value: str) -> str:
    if value.startswith("/") and os.path.isfile(value):
        try:
            return base64.b64encode(Path(value).read_bytes()).decode("utf-8")
        finally:
            os.unlink(value)
    return value


def _parse_multiview_output(multiview_json: np.ndarray) -> MultiviewOutput:
    try:
        raw = json.loads(multiview_json.item())
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("backend returned invalid multiview output") from exc
    # Collected first: validation rewrites raw. No staged file may outlive this call.
    staged = staged_paths_in_output(raw)
    try:
        return _validate_multiview_output(raw)
    finally:
        unlink_staged_files(staged)


def _validate_multiview_output(raw: Any) -> MultiviewOutput:
    if not isinstance(raw, dict):
        raise RuntimeError("backend returned invalid multiview output")
    videos = raw.get("videos")
    if not isinstance(videos, list) or not videos:
        raise RuntimeError("multiview response contains no camera videos")
    public_videos = []
    for item in videos:
        if not isinstance(item, dict):
            raise RuntimeError("multiview response contains an invalid camera video")
        media = item.get("b64_video", item.get("path"))
        if not isinstance(media, str) or not media:
            raise RuntimeError("multiview camera video is missing media")
        public_videos.append(
            {"camera_key": item.get("camera_key"), "b64_video": _path_or_b64_media(media)}
        )
    raw["videos"] = public_videos
    lidar = raw.get("lidar")
    if lidar is not None:
        if not isinstance(lidar, dict):
            raise RuntimeError("multiview response contains an invalid lidar output")
        # An inline payload wins; the staged file is then only removed, not read.
        inline = lidar.get("b64_frames")
        media = inline if inline is not None else lidar.get("path")
        if not isinstance(media, str) or not media:
            raise RuntimeError("multiview lidar output is missing media")
        lidar["b64_frames"] = _path_or_b64_media(media)
        lidar.pop("path", None)
        raw["lidar"] = lidar
    try:
        return MultiviewOutput.model_validate(raw)
    except ValidationError as exc:
        # The backend built this payload, so a mismatch is a server fault, not a 422.
        raise RuntimeError("backend returned an invalid multiview output") from exc


def _build_action_args(
    request: GeneratorRequest, image_size: tuple[int, int] | None, input_path: str, config: GeneratorConfig
) -> tuple[int, int, dict[str, Any]]:
    if config.core.model_variant in DROID_MODEL_VARIANTS:
        return POLICY_DROID_IMAGE_WIDTH, POLICY_DROID_IMAGE_HEIGHT, build_policy_droid_extra_args(request)
    if request.model_mode == "inverse_dynamics":
        info = probe_video(input_path)
        width, height = info.width, info.height
    else:
        width, height = image_size
    return width, height, request.action_params.to_omni_extra_args(request.model_mode)


def _build_transfer_args(
    request: VideoToVideoRequest,
    *,
    input_path: str,
    request_dir: str,
    width: int,
    height: int,
    allow_url_input: bool,
) -> dict[str, Any]:
    transfer = request.transfer
    decoded_bytes = 0
    if input_path:
        decoded_bytes = Path(input_path).stat().st_size
        require_transfer_video(
            probe_video(input_path),
            num_output_frames=request.num_frames,
            target_width=width,
            target_height=height,
            label="Transfer source video",
        )
    args: dict[str, Any] = {}
    for hint_key in TRANSFER_HINT_KEYS:
        condition = getattr(transfer, hint_key)
        if condition is None:
            continue
        if condition is True:
            args[hint_key] = {}
            continue
        if condition.video is not None:
            decoded = decode_media_input(
                condition.video,
                media_type="video",
                temp_dir=request_dir,
                filename=f"transfer_{hint_key}.mp4",
                allow_url=allow_url_input,
                max_bytes=MAX_VIDEO_INPUT_BYTES,
            )
            decoded_bytes += Path(decoded.path).stat().st_size
            if decoded_bytes > MAX_TRANSFER_INPUT_BYTES:
                raise ValueError(
                    f"Transfer video inputs exceed the {MAX_TRANSFER_INPUT_BYTES} byte aggregate decoded-size limit."
                )
            require_transfer_video(
                probe_video(decoded.path),
                num_output_frames=request.num_frames,
                target_width=width,
                target_height=height,
                label=f"Transfer {hint_key} control",
                allow_last_frame_padding=hint_key == "wsm",
            )
            args[hint_key] = {"control_path": decoded.path}
        elif isinstance(condition, EdgeTransferCondition):
            args[hint_key] = {"preset_edge_threshold": condition.preset_edge_threshold or "medium"}
        elif isinstance(condition, BlurTransferCondition):
            args[hint_key] = {"preset_blur_strength": condition.preset_blur_strength or "medium"}
        else:
            raise ValueError(f"Transfer {hint_key} requires a control video.")
        if "control_weight" in condition.model_fields_set:
            args[hint_key]["control_weight"] = condition.control_weight
    args.update(
        control_guidance=transfer.control_guidance,
        num_video_frames_per_chunk=transfer.num_video_frames_per_chunk,
        num_conditional_frames=transfer.num_conditional_frames,
        num_first_chunk_conditional_frames=transfer.num_first_chunk_conditional_frames,
        resolution=request.resolution.split("_", 1)[0],
        max_frames=request.num_frames,
    )
    logger.info("TRANSFER hints=%s decoded_input_bytes=%d", list(transfer.enabled_hints), decoded_bytes)
    return args


def _build_v2v_args(request: VideoToVideoRequest, input_path: str) -> dict[str, Any]:
    require_conditioning_frames(
        probe_video(input_path),
        request.condition_frame_indexes_vision,
        temporal_compression_factor=TEMPORAL_COMPRESSION_FACTOR,
    )
    return {
        "condition_frame_indexes_vision": request.condition_frame_indexes_vision,
        "condition_video_keep": request.condition_video_keep,
    }


def _parse_action_output(request: GeneratorRequest, action_json: np.ndarray | None) -> Cosmos3ActionOutput | None:
    raw = json.loads(action_json.item()) if action_json is not None else None
    predicts_action = request.model_mode in _PREDICTED_ACTION_MODES
    if raw is None:
        if predicts_action:
            raise RuntimeError(f"{request.model_mode} request produced no predicted action")
        return None
    if not predicts_action:
        raise RuntimeError(
            "backend returned a predicted action for a request that does not predict actions"
        )
    action = Cosmos3ActionOutput.model_validate(raw)
    if action.action_mode != request.model_mode:
        raise RuntimeError(
            "backend action_mode does not match the request: "
            f"got {action.action_mode!r}, expected {request.model_mode!r}"
        )
    return action
