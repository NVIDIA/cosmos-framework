# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Request-complete VPP2 inference; only weights persist between requests."""

import numpy as np
import torch


class StatelessModel:
    def __init__(self, config: dict) -> None:
        from XPolicyLab.policy.VPP2.model import Model

        wrapper = Model(config)
        self.policy = wrapper.model
        self.action_horizon = wrapper.action_horizon
        self._pack_state = Model._pack_robodojo_ee16_state
        self._unpack_actions = Model._unpack_robodojo_ee16_actions

    def describe(self) -> dict:
        p = self.policy
        return dict(
            protocol="vpp2-history-v1",
            history_frames=p.history_condition_frames,
            history_stride=p.history_stride,
            buffer_size=p.history_buffer_size,
            seed=p.base_seed,
            video_seed_offset=p.video_seed_offset,
            replan_steps=p.replan_steps,
            runtime=dict(
                torch=torch.__version__,
                cuda=torch.version.cuda,
                default_dtype=str(torch.get_default_dtype()),
                default_device=str(torch.get_default_device()),
                matmul_precision=torch.get_float32_matmul_precision(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
                flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                math_sdp=torch.backends.cuda.math_sdp_enabled(),
                bf16_reduced_precision=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                fp16_reduced_precision=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                blas=str(torch.backends.cuda.preferred_blas_library()),
            ),
        )

    def prepare(self, request: dict) -> dict:
        from vpp2.data import DEFAULT_PROMPT
        from vpp2.policy import _normalized_to_uint8, _uint8_to_normalized

        p = self.policy
        if request.get("protocol") != "vpp2-history-v1":
            raise ValueError("Unsupported VPP2 request protocol")
        frames, indices = request["frames"], request["indices"]
        if not 1 <= len(frames) <= 9 or len(indices) != 9:
            raise ValueError("Expected anchor plus eight selected history frames")
        if any(type(i) is not int or not 0 <= i < len(frames) for i in indices):
            raise ValueError("Invalid history frame indices")
        for name in ("action_seed", "video_seed"):
            if type(request[name]) is not int or not 0 <= request[name] < 2**63:
                raise ValueError("Explicit nonnegative seeds are required")
        instruction = request["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Instruction is required")
        state = self._pack_state({"state": request["state"]})
        if not np.isfinite(state).all():
            raise ValueError("State must be finite")
        # Preserve the original camera composition, BF16 rounding and uint8
        # history quantization. The current image remains unquantized as upstream.
        images = []
        for frame in frames:
            images.append(
                p._compose_observation_image(
                    {
                        "observation": {
                            target: {"rgb": frame["vision"][source]["color"]}
                            for source, target in (
                                ("cam_head", "head_camera"),
                                ("cam_left_wrist", "left_camera"),
                                ("cam_right_wrist", "right_camera"),
                            )
                        }
                    }
                )
            )
        image = images[indices[-1]]
        compact = [_normalized_to_uint8(value) for value in images]
        # [1, 3, 9, H, W]: episode anchor followed by eight temporal samples.
        condition = _uint8_to_normalized([compact[i] for i in indices]).unsqueeze(0)
        condition = condition.to(device=image.device, dtype=image.dtype).contiguous()
        proprio = p._normalize_state(state)
        return dict(
            prompt=DEFAULT_PROMPT.format(task=instruction),
            input_image=image,
            condition_video=condition,
            proprio=proprio,
            action_seed=request["action_seed"],
            video_seed=request["video_seed"],
        )

    def finish(self, action) -> list:
        values = self.policy._denormalize_action(action)[0]
        return self._unpack_actions(values[: self.policy.replan_steps])

    def predict(self, request: dict) -> list:
        p = self.policy
        inputs = self.prepare(request)
        inputs["seed"] = inputs.pop("action_seed")
        with torch.no_grad():
            prediction = p.model.infer_action(
                **inputs,
                action_horizon=p.action_horizon,
                negative_prompt=p.negative_prompt,
                text_cfg_scale=p.text_cfg_scale,
                num_inference_steps=p.num_inference_steps,
                sigma_shift=p.sigma_shift,
                rand_device=p.rand_device,
                tiled=p.tiled,
                num_video_frames=p.num_video_frames,
                return_one_step_video=False,
                return_full_video=False,
                full_video_num_inference_steps=None,
            )
        return self.finish(prediction["action"])

    def predict_batch(self, requests: list[dict]) -> list:
        from cosmos_framework.posttrain.model.vpp2.serving.batch import infer_actions
        from cosmos_framework.posttrain.model.vpp2.serving.kernels import RequestLinearMode

        with RequestLinearMode(len(requests)):
            actions = infer_actions(self.policy, [self.prepare(request) for request in requests])
        return [self.finish(action) for action in actions]


def decode_request(request: dict) -> dict:
    import msgpack
    from client_server.ws.protocol.codec import decode_frame
    from XPolicyLab.utils.process_data import decode_obs_images

    from cosmos_framework.posttrain.model.vpp2.serving.history import decompress_frame

    request = decode_frame(msgpack.packb(request, use_bin_type=True))
    if request.get("frame_codec") != "msgpack-zlib" or not 1 <= len(request["frames"]) <= 9:
        raise ValueError("Invalid VPP2 frame encoding")
    return dict(
        request, frames=[decode_obs_images(decode_frame(decompress_frame(frame))) for frame in request["frames"]]
    )
